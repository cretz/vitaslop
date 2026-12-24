//! Browser app entry. A wasm-bindgen cdylib that runs the whole blob-free
//! north-star path in the browser: load the cube velf, transpile ARM/Thumb/VFP
//! to wasm, run it on the browser's own `WebAssembly` engine (see [`web_vm`]),
//! capture the GXM command stream, and play the captured frames back to a WebGPU
//! canvas through the shared cube pipeline (`vitaslop_platform::gpu`) - the same
//! pipeline the native headless renderer uses as its pixel oracle. No Sony shader
//! blob, no server: everything runs client-side.
//!
//! # Milestone boundary
//! This first browser milestone runs the guest CPU to completion up front (a
//! scripted input world, a few hundred frames), then loops the captured scenes
//! on `requestAnimationFrame`. That is enough for the primary payoff - the first
//! real perf read on browser wasm - and stays honest about what is not here yet:
//! *live* per-frame execution and interactive input need the guest to yield each
//! frame, which is the cooperative-scheduler milestone. The keyboard/gamepad ->
//! SceCtrl seam lands with that. Until then input is the scripted world below.
//!
//! The whole crate is gated to `wasm32`: on a native host build it is empty, so a
//! workspace build does not drag the browser stack onto the desktop toolchain.
#![cfg(target_arch = "wasm32")]
// The wasm-threads bundle (build.mjs, under RUSTC_BOOTSTRAP) blocks a guest worker on its
// doorbell with the `memory.atomic.wait32` instruction directly - see `smp::bell_wait`. The
// intrinsic is still unstable in `std::arch`; the single-threaded bundle never names it.
#![cfg_attr(target_feature = "atomics", feature(stdarch_wasm_atomic_wait))]

/// >>> EVERY ALLOCATION IS COUNTED. See [`vitaslop_platform::heap`].
///
/// `memory_size(0)` - what the `MEMORY` panel line has always printed - is a page count that
/// never falls, so by the time it is large the allocation that made it large is gone. This
/// counts LIVE bytes, which fall when a cache is evicted, and the high-water mark, which is what
/// the wasm heap actually took pages for and can never give back.
///
/// Under it, the threads bundle's 16 MB-step heap (`heap::PrivateHeap`; a pass-through elsewhere).
#[global_allocator]
static ALLOC: vitaslop_platform::heap::Counting<vitaslop_platform::heap::PrivateHeap<std::alloc::System>> =
    vitaslop_platform::heap::Counting(vitaslop_platform::heap::PrivateHeap(std::alloc::System));

mod audio;
mod browser_sched;
mod conformance;
mod frame_replay;
mod frontend;
mod input;
mod location;
mod logging;
mod opfs;
mod playbook;
mod smp;
mod web_vm;

pub use conformance::run_conformance;

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use input::{BrowserWorld, InputState};
use vitaslop_loader as loader;
use vitaslop_platform::gpu::{CubeRenderer, GxmRenderer};
use vitaslop_platform::present_scale;
use vitaslop_runtime::capture::Scene;
use vitaslop_runtime::render::RenderSceneBuilder;
use vitaslop_runtime::{CtrlFrame, RunReport, VitaEnv, World};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::HtmlCanvasElement;

/// The committed clean-room cube (velf), embedded so the page needs no server.
const CUBE: &[u8] = include_bytes!("../../vitaslop-conformance-suite-vita/cube-src/cube.velf");

/// The Vita display resolution the cube targets.
const WIDTH: u32 = 960;
const HEIGHT: u32 = 544;

thread_local! {
    /// The canvas's size in DEVICE pixels, as the page last measured it (`worker_set_output_size`)
    /// - `(0, 0)` until it says. See `present_scale` for why the canvas is no longer 960x544.
    static OUTPUT_SIZE: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

/// Worker entry point: the page measured the canvas at `w`x`h` DEVICE pixels (its CSS box times
/// `devicePixelRatio`, the letterboxed picture's own rectangle). The next present sizes the
/// canvas to it and scales the console's 960x544 picture into it - see `present_scale`.
/// `0x0` (or 960x544) restores the old path: the canvas is the picture and the browser scales it.
#[wasm_bindgen]
pub fn worker_set_output_size(w: u32, h: u32) {
    // Bounded: a canvas bigger than any screen is a measuring mistake, not a request.
    OUTPUT_SIZE.with(|c| c.set((w.min(8192), h.min(8192))));
}
/// Background clear color, matching the native render tests.
const CLEAR: [u8; 4] = [16, 16, 24, 255];
/// Frames of guest execution to run up front. More frames give a better perf
/// sample and more captured scenes to loop.
const FRAMES: u32 = 300;

/// A scripted input world for the run-to-completion pass: a virtual 60 Hz clock,
/// no input for `frames` frames, then START to trigger the cube's clean teardown
/// (`sceGxmTerminate`), which halts the run. The deterministic twin of the native
/// `RunFor` test world. Live input arrives with the cooperative scheduler.
struct ScriptedWorld {
    polls: u32,
    frames: u32,
}

impl World for ScriptedWorld {
    fn monotonic_us(&mut self) -> u64 {
        self.polls as u64 * 16_666
    }
    fn wall_us(&mut self) -> u64 {
        0
    }
    fn poll_ctrl(&mut self, _port: u32) -> CtrlFrame {
        self.polls += 1;
        let mut f = CtrlFrame::default();
        if self.polls > self.frames {
            f.buttons = 0x0000_0008; // START
        }
        f
    }
    fn fill_random(&mut self, buf: &mut [u8]) {
        buf.fill(0);
    }
}

/// The result of the CPU pass: the captured scenes plus the timings that are the
/// point of this milestone.
struct CpuRun {
    scenes: Vec<Scene>,
    transpile_ms: f64,
    run_ms: f64,
    /// How the scheduler run ended (for the status line / diagnostics).
    report: String,
}

/// Run the cube through the browser PREEMPTIVE scheduler (the JSPI engine over the
/// shared `SchedCore`), the same architecture the real multi-thread game needs. The
/// cube is single-threaded, so it exercises the loop's Continue/Yield(flip)/Halt path
/// and proves JSPI suspension drives a real transpiled guest in the browser. Returns
/// the captured scenes and timings.
async fn run_cube_scheduled() -> Result<CpuRun, JsValue> {
    let perf = web_sys::window()
        .and_then(|w| w.performance())
        .ok_or_else(|| JsValue::from_str("no performance clock"))?;

    let m = loader::load(CUBE).map_err(|e| JsValue::from_str(&format!("load: {e:?}")))?;
    // Emit an importable shared linear memory so every guest thread's instance can
    // share one address space (the scheduler's requirement).
    let mut inputs = m.program_inputs();
    inputs.import_memory = true;

    let t0 = perf.now();
    let artifact = vitaslop_transpiler::transpile(&inputs.program())
        .map_err(|e| JsValue::from_str(&format!("transpile: {e:?}")))?;
    let transpile_ms = perf.now() - t0;

    let imports: Vec<(u32, u32)> =
        m.imports.iter().map(|i| (i.library_nid, i.func_nid)).collect();
    let world = Box::new(ScriptedWorld { polls: 0, frames: FRAMES });
    let mut venv = VitaEnv::new(imports, inputs.base, inputs.mem_bytes, world);
    venv.state.halt_on_terminate = true;
    venv.state.set_preemptive(true);

    let main_sp = inputs.base.wrapping_add(inputs.mem_bytes);
    let module = browser_sched::compile_module(&artifact.wasm).await?;
    let mut sched = browser_sched::BrowserSched::new(
        module,
        &inputs.code,
        inputs.base,
        artifact.mem_pages,
        artifact.mirror_off,
        artifact.dirty_off,
        0,
        m.entry & !1,
        main_sp,
        venv,
    )?;

    let t1 = perf.now();
    let report =
        browser_sched::run_frames(sched.core_mut(), FRAMES as u64, 50_000_000, &mut |_| {}, None).await;
    let run_ms = perf.now() - t1;

    let scenes = sched.host.lock().unwrap().state.capture.scenes.clone();
    Ok(CpuRun { scenes, transpile_ms, run_ms, report: format!("{report:?}") })
}

/// A live frames-per-second meter driven off the render loop's own wall clock. It
/// counts presented frames and, twice a second, publishes the rate to the page's
/// `#fps` element. The cost is a `performance.now()` read and an integer bump per
/// frame plus one DOM text write per half-second, so it is cheap enough to leave on
/// always rather than behind a debug flag - the number is the whole point of a
/// browser build, and users should see it live.
struct FpsMeter {
    perf: web_sys::Performance,
    report: Report,
    window_start: f64,
    window_frames: u32,
    /// Last published rate, so callers (and a headless test) can read it back.
    last_fps: f64,
    /// Guest display flips retired in this window, which is a DIFFERENT rate from the
    /// presented one whenever the loop runs more than one frame per present. See
    /// [`FpsMeter::note_guest_frames`].
    window_guest_frames: u32,
    /// Last published guest-flip rate, i.e. the emulated speed's numerator.
    last_guest_fps: f64,
    /// The emulated game clock, in microseconds, at the start of this window and at the
    /// last frame - the numerator of the SPEED percentage. See [`FpsMeter::note_clock`].
    window_clock_us: u64,
    last_clock_us: u64,
    /// While set, the meter publishes what it is doing INSTEAD of a rate. A fast-forward
    /// presents once per event-loop tick rather than once per guest frame, so the rate it
    /// would compute describes the tick cadence and nothing about how fast the emulator
    /// runs. Publishing that number would be worse than publishing none.
    paused: bool,
}

/// How often to recompute and publish the rate. Half a second is responsive but
/// long enough to average out per-frame jitter.
const FPS_WINDOW_MS: f64 = 500.0;


/// A sink for the small status/FPS/perf strings the run publishes to the page. On the
/// main thread it writes DOM elements by id; in a Web Worker (which has no DOM) it
/// forwards `(id, text)` to a JS callback that turns it into a `postMessage` the page
/// applies - so the same live loop reports its metrics either way.
#[derive(Clone)]
struct Report {
    sink: Rc<dyn Fn(&str, &str)>,
    /// When each id was last published, for the rate limit in [`Report::emit`]. Shared
    /// across clones, because the live loop clones this per frame for its progress
    /// callback and a per-clone limiter would not limit anything.
    last: Rc<RefCell<std::collections::HashMap<String, f64>>>,
    perf: Option<web_sys::Performance>,
}

impl Report {
    /// Main-thread sink: `document.getElementById(id).textContent = text`.
    fn dom() -> Report {
        let document = web_sys::window().and_then(|w| w.document());
        Report {
            sink: Rc::new(move |id: &str, text: &str| {
                if let Some(el) = document.as_ref().and_then(|d| d.get_element_by_id(id)) {
                    el.set_text_content(Some(text));
                }
            }),
            last: Rc::new(RefCell::new(std::collections::HashMap::new())),
            perf: global_performance(),
        }
    }

    /// Worker sink: forward `(id, text)` to a JS callback (which posts it to the page).
    fn callback(f: js_sys::Function) -> Report {
        Report {
            sink: Rc::new(move |id: &str, text: &str| {
                let _ = f.call2(
                    &JsValue::UNDEFINED,
                    &JsValue::from_str(id),
                    &JsValue::from_str(text),
                );
            }),
            last: Rc::new(RefCell::new(std::collections::HashMap::new())),
            perf: global_performance(),
        }
    }

    /// Publish `text` under `id`, at most [`REPORT_MIN_INTERVAL_MS`] apart per id.
    ///
    /// # Why a status line has to be rate-limited
    /// From a worker every emit is a `postMessage`, and the page's handler runs on the
    /// MAIN thread. The live loop emits per FRAME, and a fast-forward runs as many frames
    /// as fit each tick - so a healthy fast-forward posts thousands of messages a second
    /// at a main thread that can only drain them one task at a time. The queue then grows
    /// without bound, the page stops answering anything (including the harness asking how
    /// far the run has got), and eventually something is killed.
    ///
    /// That is the "page stopped answering while Chrome was still burning CPU" that went
    /// unexplained for two sessions. A status nobody can read is worth nothing, and ten a
    /// second is already more than a human or a 15-second poller can use.
    fn emit(&self, id: &str, text: &str) {
        let now = self.now();
        let mut last = self.last.borrow_mut();
        match last.get(id) {
            Some(&t) if now - t < REPORT_MIN_INTERVAL_MS => return,
            _ => last.insert(id.to_string(), now),
        };
        drop(last);
        (self.sink)(id, text);
    }

    /// Publish unconditionally, ignoring the rate limit. For the last word on a run - the
    /// frame it ended at and why - which must never be the one the limiter drops.
    fn emit_final(&self, id: &str, text: &str) {
        self.last.borrow_mut().insert(id.to_string(), self.now());
        (self.sink)(id, text);
    }

    fn now(&self) -> f64 {
        self.perf.as_ref().map(|p| p.now()).unwrap_or(0.0)
    }
}

/// Smallest gap between two published updates of the same id. Ten a second: faster than
/// anything reads them, slow enough that the transport cannot be saturated.
const REPORT_MIN_INTERVAL_MS: f64 = 100.0;

impl FpsMeter {
    fn new(perf: web_sys::Performance, report: Report) -> FpsMeter {
        let now = perf.now();
        FpsMeter {
            perf,
            report,
            window_start: now,
            window_frames: 0,
            last_fps: 0.0,
            window_guest_frames: 0,
            last_guest_fps: 0.0,
            window_clock_us: 0,
            last_clock_us: 0,
            paused: false,
        }
    }

    /// Record `n` retired guest display flips. Called by the live loop for every frame it
    /// runs, presented or not.
    ///
    /// # Why the presented rate is not the emulated speed
    /// The percentage this meter publishes used to be `presents / 60`, and that is only the
    /// emulated speed when the loop presents every frame it runs. It does not: it presents
    /// at most the newest scene per tick, so a tick that ran two frames showed one. A device
    /// capture read `fps 37 (61% speed)` alongside `1.5 guest frames per present` - the
    /// guest was retiring 56 flips a second, i.e. running at 93% of console speed, and the
    /// headline number understated it by the exact frames-per-present ratio.
    ///
    /// That is not a cosmetic error. It says the emulator is CPU-bound when the real defect
    /// is that it is discarding finished pictures, and those two have nothing in common: one
    /// is a month of guest-CPU work and the other is the pacing policy twenty lines below.
    /// Both numbers are published now, because both are real and they answer different
    /// questions - "is the world running at the right speed" and "how much of it can I see".
    fn note_guest_frames(&mut self, n: u32) {
        self.window_guest_frames += n;
    }

    /// Drop the in-flight window and start a fresh one.
    ///
    /// Called when the run changes character (leaving a fast-forward), so the first rate
    /// published afterwards is measured entirely under the new regime rather than
    /// averaging across the change.
    fn reset(&mut self) {
        self.window_start = self.perf.now();
        self.window_frames = 0;
        self.last_fps = 0.0;
        self.window_guest_frames = 0;
        self.last_guest_fps = 0.0;
        self.window_clock_us = self.last_clock_us;
    }

    /// Record the emulated game clock. See [`FpsMeter::note_clock`] for why the speed is
    /// computed from this and not from the flip rate.
    fn note_clock(&mut self, clock_us: u64) {
        if self.window_clock_us == 0 {
            self.window_clock_us = clock_us;
        }
        self.last_clock_us = clock_us;
    }

    /// Suspend or resume rate publishing. See [`FpsMeter::paused`].
    fn set_paused(&mut self, paused: bool) {
        if paused != self.paused {
            self.paused = paused;
            self.reset();
        }
    }

    /// Record one presented frame; publish the rate when the window elapses.
    fn tick(&mut self) {
        if self.paused {
            self.report.emit("fps", "fps: -- (fast-forwarding, not a real-time rate)");
            return;
        }
        self.window_frames += 1;
        let now = self.perf.now();
        let dt = now - self.window_start;
        if dt >= FPS_WINDOW_MS {
            self.last_fps = self.window_frames as f64 * 1000.0 / dt;
            self.last_guest_fps = self.window_guest_frames as f64 * 1000.0 / dt;
            // >>> SPEED IS EMULATED SECONDS PER REAL SECOND, NOT FLIPS OVER 60.
            //
            // The old percentage was `guest flips / 60`, which assumes every title presents
            // sixty times a second. A 30 fps title does not, ON HARDWARE, so that reading
            // called a perfectly-paced run "50% speed" - and it is the headline number a
            // device capture is read from. MEASURED on one retail title's round in a browser:
            // 31 flips a second, `50% speed` by the old rule, while its emulated clock ran at
            // 1.01x real time - i.e. exactly console speed.
            //
            // The clock IS the guest's own experience of time (its timers, its animation
            // rates and its audio are all billed in it), so its rate against the wall is what
            // "how fast is this running" means, at any frame rate. The flip rate is still
            // published beside it: that is what a player SEES, and the two answer different
            // questions.
            let speed = (self.last_clock_us.saturating_sub(self.window_clock_us)) as f64
                / (dt * 1000.0)
                * 100.0;
            let text = if self.last_guest_fps > self.last_fps + 0.5 {
                format!(
                    "fps: {:.0} shown of {:.0} run ({speed:.0}% speed - {:.0}% of the frames the emulator computed were DISCARDED unpresented)",
                    self.last_fps,
                    self.last_guest_fps,
                    100.0 * (1.0 - self.last_fps / self.last_guest_fps),
                )
            } else {
                format!("fps: {:.0} ({speed:.0}% speed)", self.last_fps)
            };
            self.report.emit("fps", &text);
            self.window_start = now;
            self.window_frames = 0;
            self.window_guest_frames = 0;
            self.window_clock_us = self.last_clock_us;
        }
    }
}

/// GPU state for the playback loop, owned across `requestAnimationFrame` ticks.
struct Playback {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    cube: CubeRenderer,
    depth: wgpu::TextureView,
    scenes: Vec<Scene>,
    frame: usize,
    fps: FpsMeter,
    /// The adapter and surface this run actually got, for the status line.
    describe: String,
}

impl Playback {
    /// Acquire WebGPU on `canvas` and build the shared cube pipeline.
    async fn new(canvas: HtmlCanvasElement, scenes: Vec<Scene>) -> Result<Playback, JsValue> {
        canvas.set_width(WIDTH);
        canvas.set_height(HEIGHT);

        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| JsValue::from_str(&format!("create_surface: {e}")))?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
                apply_limit_buckets: false,
            })
            .await
            .map_err(|_| JsValue::from_str("no WebGPU adapter (browser support required)"))?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vitaslop-web"),
                required_features: vitaslop_platform::gpu::wanted_features(&adapter),
                required_limits: vitaslop_platform::gpu::device_limits(&adapter),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            })
            .await
            .map_err(|e| JsValue::from_str(&format!("request_device: {e}")))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats[0];
        // >>> ASK FOR OPAQUE, DO NOT TAKE WHATEVER THE ADAPTER LISTS FIRST.
        //
        // `alpha_modes[0]` is the adapter's preference, and adapters disagree: this machine's
        // GPU lists an opaque mode first and the canvas composites as drawn, while a CI runner
        // painted a canvas that came back FULLY TRANSPARENT - 88% of it never written, no cube
        // pixels at all - with the loop presenting at 60 fps the whole time. A premultiplied
        // surface whose contents are treated as already-multiplied is exactly what that looks
        // like. This page draws an opaque picture and there is nothing behind it, so the mode
        // is a fact about the content rather than a preference to inherit.
        let alpha_mode = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
            wgpu::CompositeAlphaMode::Opaque
        } else {
            caps.alpha_modes[0]
        };
        // What the surface actually settled on, returned to the caller so a headless run says
        // it out loud. A run that renders nothing and a run that renders correctly are
        // indistinguishable from a frame COUNT, and the frame count was 60 fps in both.
        let describe = format!(
            "{:?} {:?}, surface {format:?} {alpha_mode:?}",
            adapter.get_info().backend,
            adapter.get_info().device_type,
        );
        surface.configure(
            &device,
            &wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                color_space: wgpu::SurfaceColorSpace::Auto,
                width: WIDTH,
                height: HEIGHT,
                present_mode: wgpu::PresentMode::Fifo,
                alpha_mode,
                view_formats: vec![],
                desired_maximum_frame_latency: 2,
            },
        );

        let cube = CubeRenderer::new(&device, format);
        let depth = make_depth(&device);
        let perf = web_sys::window()
            .and_then(|w| w.performance())
            .ok_or_else(|| JsValue::from_str("no performance clock"))?;
        let fps = FpsMeter::new(perf, Report::dom());
        Ok(Playback { surface, device, queue, cube, depth, scenes, frame: 0, fps, describe })
    }

    /// Render the next captured scene to the canvas.
    fn render_next(&mut self) -> Result<(), JsValue> {
        if self.scenes.is_empty() {
            return Ok(());
        }
        let scene = &self.scenes[self.frame % self.scenes.len()];
        self.frame += 1;
        let batches = scene.draw_batches();

        // get_current_texture returns an enum in wgpu 30: render on Success or
        // Suboptimal, skip this frame on any transient status (resize, lost, etc).
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            _ => return Ok(()),
        };
        let view = frame.texture.create_view(&Default::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        self.cube
            .encode(&self.device, &self.queue, &mut encoder, &view, &self.depth, &batches, CLEAR);
        self.queue.submit([encoder.finish()]);
        self.queue.present(frame);
        self.fps.tick();
        Ok(())
    }
}

/// The cube pipeline's depth attachment, sized to the canvas.
fn make_depth(device: &wgpu::Device) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth"),
        size: wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: vitaslop_platform::gpu::depth_format(),
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    tex.create_view(&Default::default())
}

/// Drive `render_next` on every `requestAnimationFrame`. The classic wasm rAF
/// pattern: a closure that reschedules itself, kept alive by the `Rc` cell it
/// holds a reference to.
fn start_raf_loop(playback: Playback) {
    let playback = Rc::new(RefCell::new(playback));
    let holder: Rc<RefCell<Option<Closure<dyn FnMut()>>>> = Rc::new(RefCell::new(None));
    let holder2 = holder.clone();
    *holder.borrow_mut() = Some(Closure::wrap(Box::new(move || {
        if let Err(e) = playback.borrow_mut().render_next() {
            web_sys::console::error_1(&e);
            return; // Stop the loop on a render error rather than spamming.
        }
        request_animation_frame(holder2.borrow().as_ref().unwrap());
    }) as Box<dyn FnMut()>));
    request_animation_frame(holder.borrow().as_ref().unwrap());
}

fn request_animation_frame(cb: &Closure<dyn FnMut()>) {
    web_sys::window()
        .expect("window")
        .request_animation_frame(cb.as_ref().unchecked_ref())
        .expect("request_animation_frame");
}

/// Headroom below the top of the guest region for the main thread's startup stack
/// (ELF/crt scratch), matching native's `MAIN_STACK_HEADROOM`.
const MAIN_STACK_HEADROOM: u32 = 0x0010_0000;

/// The main thread's initial stack pointer: near the top of the guest region, with
/// startup headroom, 16-aligned (native's `main_stack_top`).
fn main_stack_top(base: u32, mem_bytes: u32) -> u32 {
    (base.wrapping_add(mem_bytes).wrapping_sub(MAIN_STACK_HEADROOM)) & !0xF
}

/// The browser half of the render-target WRITEBACK - see `vitaslop_runtime::rtt_writeback`
/// for why a title needs its rendered pixels back in guest memory (a baseball title reads its
/// ambient light out of a 128x128 target on the CPU, and without this it reads its allocator's
/// poison and the whole frame washes out).
///
/// Native blocks on the map and writes the same frame. The browser cannot block: the copy
/// rides the present's own encoder, the map is requested after the submit, and the bytes are
/// handed to the guest on the first LATER present whose callback has landed - one or two
/// frames behind, which for a light probe the guest re-reads every frame is invisible.
///
/// One buffer PER TARGET, reused, and a target whose previous map is still outstanding is
/// skipped this frame rather than re-encoded into a mapped buffer - WebGPU refuses the WHOLE
/// SUBMIT for that (`used in submit while mapped`), which is how the target probe once killed
/// the run it was watching.
struct RttWriteback {
    /// Per `(guest address, ring slot)`: the readback buffer, its byte size, and whether the map
    /// has landed.
    bufs: std::collections::HashMap<
        (u32, u8),
        (wgpu::Buffer, u64, std::sync::Arc<std::sync::atomic::AtomicBool>),
    >,
    /// The NEXT ring slot to try for each address. See [`RttWriteback::RING`].
    next_slot: std::collections::HashMap<u32, u8>,
    /// The sequence number the next copy of each address gets, and the newest sequence already
    /// HANDED TO THE GUEST for it.
    ///
    /// >>> WITHOUT THIS THE RING CAN GO BACKWARDS. With one buffer per target the copies were
    /// serialised by construction, so "the map that landed" was always the newest. With three in
    /// flight they can complete in any order the implementation likes, and a slot from two
    /// presents ago landing last would write STALE pixels over fresher ones - a light probe that
    /// occasionally jumps back in time, which is worse than one that updates slowly and is
    /// exactly the kind of fault that would be blamed on the guest. Deliveries are therefore
    /// dropped when they are older than one already applied.
    next_seq: std::collections::HashMap<u32, u64>,
    newest_delivered: std::collections::HashMap<u32, u64>,
    /// Copies encoded this present, awaiting their map:
    /// `(addr, slot, w, h, padded row, surface, seq)`.
    pending: Vec<(u32, u8, u32, u32, u32, vitaslop_runtime::capture::ColorSurface, u64, u32)>,
    /// Copies whose map is outstanding from an earlier present.
    in_flight: Vec<(u32, u8, u32, u32, u32, vitaslop_runtime::capture::ColorSurface, u64, u32)>,
    /// Whether the surface the targets are held in is BGRA, so the bytes are swapped to the
    /// memory-order RGBA the guest expects.
    bgra: bool,
    /// >>> WHETHER THE GUEST IS ACTUALLY BEING FED: copies encoded, copies handed to the guest,
    /// and copies SKIPPED because every slot for that target was still in flight. Cumulative;
    /// the panel prints and the reader divides.
    ///
    /// This exists because a washed-out picture could not be told apart from a STARVED
    /// writeback. MEASURED on this machine, one build, one input script, one frame: turning the
    /// writeback off entirely takes a baseball title's at-bat from a frame mean of 135,132,124 to
    /// 203,180,144 - the device's exact look - because the guest's auto-exposure reads its
    /// light probe out of guest memory and raises the exposure until it clamps when that probe
    /// is dark. So "is the probe being written back, and how often" is the question the whole
    /// picture turns on, and no dump could answer it.
    captured: u64,
    delivered: u64,
    skipped_in_flight: u64,
    /// Copies that landed AFTER a newer copy of the same target had already been applied. See
    /// `next_seq`. Not an error - it is the ring doing its job - but a large share means the
    /// slots are completing badly out of order and is worth seeing.
    dropped_stale: u64,
    /// `VITASLOP_RTT_WRITEBACK_DELAY_MS`: a copy is not handed over, and its slot stays mapped,
    /// until this long after it was CAPTURED - the desktop rig for a device whose GPU runs
    /// hundreds of milliseconds behind (the phone's baseball title read ~400 ms), so the ring's pressure
    /// and the probe's staleness can be measured here. 0 = off.
    delay_ms: f64,
    /// When each `(addr, slot)` copy was captured - for `delay_ms`, and for the AGE of every
    /// delivery below.
    captured_at: std::collections::HashMap<(u32, u8), f64>,
    /// >>> HOW LATE THE GUEST GETS ITS PIXELS: capture-to-hand-over age of every delivery,
    /// summed, counted and maxed. MEASURED with `delay_ms`: a baseball title's auto-exposure reads a 32x32
    /// target it rendered itself, and handing it pixels 400 ms old washes the whole picture out
    /// (frame mean 152,146,137 -> 247,214,124) while every copy is still delivered. So on a
    /// device whose GPU runs far behind, the SKIP share can look fine and the picture still
    /// wash - this is the number that says whether that is happening.
    age_sum_ms: f64,
    age_n: u64,
    age_max_ms: f64,
    /// When [`Self::prune_idle`] last swept, and how many readback buffers it has released.
    last_prune_ms: f64,
    released: u64,
}

impl RttWriteback {
    /// Readback buffers kept PER TARGET, rotated.
    ///
    /// # One was not enough, and the failure is invisible
    /// With a single buffer per address, a target whose previous map has not landed is SKIPPED
    /// this present - the copy cannot be re-encoded into a buffer whose map is outstanding
    /// (WebGPU refuses the WHOLE SUBMIT for a buffer used while mapped, which is how this probe
    /// once killed the run it was watching). That is harmless at 8 ms a frame, where the map
    /// lands in one. At 43 ms a frame behind a two-deep queue it is not: the map lands two or
    /// three presents later, so the slot is busy on most presents and the guest's light probe is
    /// refreshed a fraction of the time - the same starvation as no writeback at all, arriving
    /// slowly.
    ///
    /// Three slots, because the queue-depth bound admits at most two submits in flight and the
    /// present that requests the map is a third. Cheap: a probe target is 128x128 or smaller, so
    /// three slots is under 200 KB for it.
    const RING: u8 = 3;

    /// Slots for a target whose copy is `bytes` long.
    ///
    /// >>> MEASURED: THREE WAS NOT ENOUGH. On the desktop browser, with a three-slot ring,
    /// **32% of the copies this writeback wanted to make were still skipped** because every slot
    /// for that target was mapped. The device is five times slower per frame, so its share can
    /// only be worse - and a skipped copy of the LIGHT PROBE is the whole wash-out.
    ///
    /// Depth is chosen by SIZE because the memory is not free and the targets that matter are
    /// the small ones: the probe faces are 128x128 (64 KB a copy), so eight slots costs half a
    /// megabyte for the target whose starvation costs the picture, while a 256x256 or a 512x64
    /// keeps three. The cap on a writeback copy is 65,536 texels, so nothing here is unbounded.
    fn ring_for(bytes: u64) -> u8 {
        if bytes <= 64 * 1024 {
            8
        } else {
            Self::RING
        }
    }

    fn new(bgra: bool) -> Self {
        RttWriteback {
            bufs: Default::default(),
            next_slot: Default::default(),
            next_seq: Default::default(),
            newest_delivered: Default::default(),
            pending: Vec::new(),
            in_flight: Vec::new(),
            bgra,
            captured: 0,
            delivered: 0,
            skipped_in_flight: 0,
            dropped_stale: 0,
            delay_ms: vitaslop_runtime::knobs::var("VITASLOP_RTT_WRITEBACK_DELAY_MS").ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .unwrap_or(0.0),
            captured_at: Default::default(),
            age_sum_ms: 0.0,
            age_n: 0,
            age_max_ms: 0.0,
            last_prune_ms: 0.0,
            released: 0,
        }
    }

    /// A target not captured for this long gives its readback buffers back.
    const IDLE_MS: f64 = 10_000.0;

    /// >>> RELEASE THE RING OF A TARGET THE TITLE HAS STOPPED RENDERING.
    ///
    /// `bufs` is keyed by guest ADDRESS and nothing ever removed an entry, so every distinct
    /// target address a title rendered into kept up to eight readback buffers for the life of the
    /// run. MEASURED in the desktop browser (a golf title, `long3` GPU census): 351 -> 755 live
    /// `gxm-rtt-writeback` buffers over three minutes of golf, still climbing. A slot with a copy
    /// pending or in flight is never touched; everything else idle for `IDLE_MS` is destroyed,
    /// and the address's sequence state goes with its last slot - with nothing in flight there is
    /// no older copy left for the ordering guard to hold back.
    fn prune_idle(&mut self) {
        let now = Self::now_ms();
        if now - self.last_prune_ms < Self::IDLE_MS {
            return;
        }
        self.last_prune_ms = now;
        let busy: std::collections::HashSet<(u32, u8)> =
            self.in_flight.iter().chain(self.pending.iter()).map(|p| (p.0, p.1)).collect();
        let captured_at = &self.captured_at;
        let mut dead = Vec::new();
        self.bufs.retain(|k, (buf, ..)| {
            let idle = captured_at.get(k).is_none_or(|t| now - t > Self::IDLE_MS);
            if idle && !busy.contains(k) {
                dead.push(*k);
                buf.destroy();
                false
            } else {
                true
            }
        });
        self.released += dead.len() as u64;
        for k in &dead {
            self.captured_at.remove(k);
        }
        let live: std::collections::HashSet<u32> = self.bufs.keys().map(|k| k.0).collect();
        for (addr, _) in dead {
            if !live.contains(&addr) {
                self.next_slot.remove(&addr);
                self.next_seq.remove(&addr);
                self.newest_delivered.remove(&addr);
            }
        }
    }


    /// Copies whose map has not landed yet. See `writeback_sync_ms` in `live_loop`.
    fn unlanded(&self) -> usize {
        self.in_flight
            .iter()
            .filter(|p| {
                !self
                    .bufs
                    .get(&(p.0, p.1))
                    .is_some_and(|(_, _, r)| r.load(std::sync::atomic::Ordering::Relaxed))
            })
            .count()
    }

    /// The oldest not-yet-landed copy as `(addr, w, h, age ms)` - what the age bound declined
    /// on, for the panel. See [`Self::oldest_in_flight_ms`].
    fn oldest_in_flight(&self) -> Option<(u32, u32, u32, f64)> {
        let now = Self::now_ms();
        self.in_flight
            .iter()
            .filter(|p| {
                !self
                    .bufs
                    .get(&(p.0, p.1))
                    .is_some_and(|(_, _, r)| r.load(std::sync::atomic::Ordering::Relaxed))
            })
            .filter_map(|p| self.captured_at.get(&(p.0, p.1)).map(|t| (p.0, p.2, p.3, now - t)))
            .max_by(|a, b| a.3.total_cmp(&b.3))
    }

    /// `(mean, max)` capture-to-hand-over age in ms since the last call, then reset - so the
    /// panel reads it per WINDOW. See `age_sum_ms`.
    fn take_ages(&mut self) -> (f64, f64) {
        let r = (self.age_sum_ms / self.age_n.max(1) as f64, self.age_max_ms);
        self.age_sum_ms = 0.0;
        self.age_n = 0;
        self.age_max_ms = 0.0;
        r
    }

    // The cached clock: an uncached `Reflect::get("performance")` here, on the early-batch path,
    // was 2.3% of the run worker in a baseball at-bat profile (prof26b).
    fn now_ms() -> f64 {
        perf_now()
    }

    /// `(captured, delivered, skipped because every slot was in flight, dropped as stale)`
    /// since the run began.
    fn counts(&self) -> (u64, u64, u64, u64) {
        (self.captured, self.delivered, self.skipped_in_flight, self.dropped_stale)
    }

    /// Encode the copies. Call before the submit that carries `encoder`.
    fn capture(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        targets: &[(u32, &wgpu::Texture, u32, u32)],
        scenes: &[Scene],
    ) {
        let cap = vitaslop_runtime::rtt_writeback::rtt_writeback_texels();
        if cap == 0 {
            return;
        }
        self.prune_idle();
        const ALIGN: u32 = 256;
        for &(addr, tex, w, h) in targets {
            // Only a target this frame's scenes render into, and of the two an address can
            // hold, the one the surface names - the same bound as native's.
            if !vitaslop_runtime::rtt_writeback::writes_back_target(scenes, addr, w, h) {
                continue;
            }
            let (w, h) = (w.max(1), h.max(1));
            let Some(surface) = vitaslop_runtime::rtt_writeback::surface_for(scenes, addr) else {
                continue;
            };
            // The whole target within the cap; above it, only the region the frame's last draw
            // into it painted, written as a surface of its own - see `writeback_region`.
            let Some((x, y, w, h, addr)) = vitaslop_runtime::rtt_writeback::writeback_region(scenes, addr, w, h, cap)
            else {
                continue;
            };
            let surface = vitaslop_runtime::capture::ColorSurface { data_addr: addr, width: w, height: h, ..surface };
            // The bytes a texel of the TEXTURE copies as - which is what lands in the buffer, and is
            // not always what the guest's surface format implies (see `take`).
            let tex_texel = tex.format().block_copy_size(None).unwrap_or(4);
            let padded = (w * tex_texel).div_ceil(ALIGN) * ALIGN;
            let size = (padded * h) as u64;
            // A FREE SLOT for this target, rather than "is this target busy at all". See `RING`
            // and `ring_for`, which is why the size is computed first.
            let busy = |slot: u8| {
                self.in_flight.iter().chain(self.pending.iter()).any(|p| p.0 == addr && p.1 == slot)
            };
            let ring = Self::ring_for(size);
            let start = *self.next_slot.get(&addr).unwrap_or(&0) % ring;
            let Some(slot) = (0..ring).map(|k| (start + k) % ring).find(|s| !busy(*s)) else {
                self.skipped_in_flight += 1;
                continue;
            };
            self.next_slot.insert(addr, (slot + 1) % ring);
            let entry = self.bufs.entry((addr, slot)).or_insert_with(|| {
                (
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("gxm-rtt-writeback"),
                        size,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    }),
                    size,
                    std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                )
            });
            if entry.1 < size {
                entry.0 = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gxm-rtt-writeback"),
                    size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                entry.1 = size;
            }
            entry.2.store(false, std::sync::atomic::Ordering::Relaxed);
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &entry.0,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            let seq = self.next_seq.entry(addr).or_insert(0);
            *seq += 1;
            let seq = *seq;
            self.captured += 1;
            self.captured_at.insert((addr, slot), Self::now_ms());
            self.pending.push((addr, slot, w, h, padded, surface, seq, tex_texel));
        }
    }

    /// Request the maps, AFTER the submit - before it they would resolve against an unwritten
    /// buffer.
    fn begin_map(&mut self) {
        for p in self.pending.drain(..) {
            if let Some((buf, size, ready)) = self.bufs.get(&(p.0, p.1)) {
                let ready = ready.clone();
                let want = (p.4 * p.3) as u64;
                buf.slice(..want.min(*size)).map_async(wgpu::MapMode::Read, move |r| {
                    // A failed map still has to release the slot, or the target is never
                    // written again; the flag means "the cycle is over", not "the bytes are
                    // good" - `take` checks the range itself.
                    if let Err(e) = &r {
                        web_sys::console::warn_1(&JsValue::from_str(&format!(
                            "rtt writeback: a readback map FAILED: {e:?}"
                        )));
                    }
                    ready.store(true, std::sync::atomic::Ordering::Relaxed);
                });
                self.in_flight.push(p);
            }
        }
    }

    /// Every target whose copy has landed, as `(addr, w, h, tight RGBA8, surface)`, unmapped
    /// and free for the next cycle.
    fn take(&mut self) -> Vec<(u32, u32, u32, Vec<u8>, vitaslop_runtime::capture::ColorSurface)> {
        let mut out = Vec::new();
        let now = Self::now_ms();
        let mut i = 0;
        while i < self.in_flight.len() {
            let (addr, slot, w, h, padded, _, seq, tex_texel) = self.in_flight[i];
            let landed = self
                .bufs
                .get(&(addr, slot))
                .is_some_and(|(_, _, r)| r.load(std::sync::atomic::Ordering::Relaxed))
                && (self.delay_ms <= 0.0
                    || self.captured_at.get(&(addr, slot)).is_none_or(|t| now - t >= self.delay_ms));
            if !landed {
                i += 1;
                continue;
            }
            let (_, _, _, _, _, surface, _, _) = self.in_flight.swap_remove(i);
            // What the write-back reads: halves for a float surface, RGBA8 for every other - see
            // `rtt_writeback::apply_one`.
            let texel_bytes = if vitaslop_platform::gpu::float_color_format(surface.format) { 8 } else { 4 };
            // Older than one already applied: unmap it and let it go. See `next_seq`.
            if self.newest_delivered.get(&addr).is_some_and(|newest| *newest >= seq) {
                self.dropped_stale += 1;
                if let Some((buf, _, _)) = self.bufs.get(&(addr, slot)) {
                    buf.unmap();
                }
                continue;
            }
            let Some((buf, size, _)) = self.bufs.get(&(addr, slot)) else { continue };
            let want = (padded * h) as u64;
            if let Ok(view) = buf.slice(..want.min(*size)).get_mapped_range() {
                // >>> THE ROWS ARE THE TEXTURE'S, AND THE TEXTURE NEED NOT BE THE SURFACE'S FORMAT.
                // A guest address can be held as RGBA8 while the scene that drew it names a float
                // surface, or as `Rgba16Float` behind a 32-bit one (see the sub-rect window in
                // gpu.rs). Rows cut at the SURFACE's width overran the buffer - MEASURED, a beach
                // title's belongings screen: a 256x256 RGBA8 texture behind a float surface, a
                // panic at index 263168 of 262144 - and the other way round they would hand the
                // write-back half floats as 8-bit colour. So the copy is read at its own texel and
                // converted to the one the write-back encodes from.
                let tight = (w * tex_texel) as usize;
                let mut raw = Vec::with_capacity(tight * h as usize);
                for row in 0..h as usize {
                    let start = row * padded as usize;
                    raw.extend_from_slice(&view[start..start + tight]);
                }
                drop(view);
                if self.bgra && tex_texel == 4 {
                    for px in raw.chunks_exact_mut(4) {
                        px.swap(0, 2);
                    }
                }
                let rgba = match (tex_texel, texel_bytes) {
                    (4, 8) => raw
                        .iter()
                        .flat_map(|&c| vitaslop_runtime::render::f32_to_half(f32::from(c) / 255.0).to_le_bytes())
                        .collect(),
                    (8, 4) => raw
                        .chunks_exact(2)
                        .map(|c| {
                            let v = vitaslop_runtime::render::half_to_f32(u16::from_le_bytes([c[0], c[1]]));
                            (v.clamp(0.0, 1.0) * 255.0).round() as u8
                        })
                        .collect(),
                    _ => raw,
                };
                if let Some(t) = self.captured_at.get(&(addr, slot)) {
                    let age = (now - t).max(0.0);
                    self.age_sum_ms += age;
                    self.age_n += 1;
                    self.age_max_ms = self.age_max_ms.max(age);
                }
                self.delivered += 1;
                self.newest_delivered.insert(addr, seq);
                out.push((addr, w, h, rgba, surface));
            }
            buf.unmap();
        }
        out
    }
}

/// Live WebGPU playback of a real title through the general GXM renderer
/// ([`GxmRenderer`]) - the browser's production render path, the GPU twin of the
/// native software oracle. Unlike the cube [`Playback`], this holds the general
/// renderer and a persistent [`RenderSceneBuilder`] (so its texture-decode cache
/// stays warm across frames), and presents one freshly-executed scene per call
/// rather than looping a canned capture.
struct LivePlayback {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    gxm: GxmRenderer,
    builder: RenderSceneBuilder,
    depth: wgpu::TextureView,
    render_format: wgpu::TextureFormat,
    /// The surface description, kept so the diagnostics panel can carry it (see the note
    /// where it is built).
    surface_line: String,
    /// The surface stores blue first, so the probe's per-channel means need swapping.
    probe_bgra: bool,
    fps: FpsMeter,
    /// The clock `present` times itself with. `FpsMeter` owns one too, but it is behind
    /// that type's own accounting; the render split needs four reads of its own.
    perf: Option<web_sys::Performance>,
    split: RenderSplit,
    /// Where the presents since the last guest frame spent their wall time - `[build, pipeline
    /// wait, acquire, encode, submit]` ms - for the lost-time list, which otherwise says only
    /// `present 40` and cannot tell a compile wait from an encode from a blocked submit.
    /// Taken (and zeroed) by [`Self::take_present_span`].
    present_span: [f64; 5],
    /// Reads back WHAT WE PRESENTED, when `VITASLOP_PRESENT_PROBE` asks for it.
    probe: Option<PresentProbe>,
    /// A playbook's pixel cues' view of the surface - see [`PixelTap`].
    pixel_tap: PixelTap,
    /// ...and how bright each offscreen target of the chain is, on the same cadence.
    targets: Option<TargetProbe>,
    /// The rendered pixels of the small offscreen targets, on their way back to guest
    /// memory. Always on; `VITASLOP_GXM_RTT_WRITEBACK=0` is the arm back.
    writeback: RttWriteback,
    /// A throwaway colour attachment for an early completion's chain (whose display pass is
    /// suppressed) - see `EarlyCompleter for LivePlayback`.
    scratch: Option<wgpu::TextureView>,
    /// The most recent probe description, waiting for the next diagnostics window.
    last_probe: Option<String>,
    /// Milliseconds from a `queue.submit` to the GPU reporting that everything submitted is
    /// DONE - the one number that says whether a `write_buffer` stall is the GPU being
    /// saturated or the staging path being ours to fix. See the `on_submitted_work_done` call
    /// in `present`. Written by a callback, read by the next diagnostics window.
    gpu_done_us: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Whether a work-done promise is already outstanding, so presents do not stack them.
    gpu_done_pending: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// >>> SUBMITS THIS THREAD HAS MADE THAT THE GPU HAS NOT YET REPORTED FINISHED.
    ///
    /// # THE QUEUE WAS UNBOUNDED, AND AN UNBOUNDED QUEUE IS A BROWSER HANG
    /// Nothing here ever asked whether the GPU had kept up before encoding the next frame, so
    /// on a device that cannot the work simply piled into the queue. MEASURED on the user's
    /// phone: `GPU WORK-DONE LATENCY 765.5 ms` against a `period` of 43.7 ms - seventeen
    /// frames of backlog - while the frame's own draws cost 1.11 ms of GPU time.
    ///
    /// The backlog does not stay in the queue. `queue.write_buffer` copies through a STAGING
    /// RING, and a ring whose chunks are all still referenced by unfinished submits cannot
    /// hand out another one until a fence retires - so the call BLOCKS, synchronously, on the
    /// worker thread. Same run: `arena write 19.1 ms` of a 21.8 ms frame, one write of
    /// **330 KB blocking 212 ms** and a worst-of-run of **1397 ms for 339 KB**. No copy of
    /// 330 KB costs that; the thread is waiting on the GPU.
    ///
    /// And a worker thread parked inside `write_buffer` is a worker that is not turning its
    /// event loop: no decoder callback, no timer, no input, no pacing, for a fifth of a second
    /// at a time. That is the user's report exactly - *"it's like it's hanging my phone, the
    /// browser stops responding... even when you show 60fps, it's like 10fps but you can't see
    /// it because it's machine/browser hang not emulator hang"*. The FPS meter is not lying;
    /// it is averaging over a window whose time went into a blocking call.
    /// [[vitaslop-a-host-call-that-never-yields-starves-the-browser]]
    ///
    /// So the depth is bounded HERE, where it can be bounded for free: a present that would
    /// make the queue deeper than [`Self::queue_depth_limit`] does nothing at all - it does
    /// not build the scenes, does not encode, does not submit - and returns
    /// [`PresentOutcome::Skipped`]. The run loop awaits its tick either way, so the thread
    /// yields, the callbacks land, the ring retires, and the NEXT present writes into a free
    /// chunk at memcpy speed.
    ///
    /// What this trades: on a device that cannot keep up, presented frames go down. That is
    /// the honest outcome and it is the one already happening - those frames were being
    /// encoded and queued behind a backlog, arriving hundreds of milliseconds late while
    /// freezing the page. A frame not drawn costs nothing; a frame drawn late costs the
    /// browser's responsiveness. On a device that CAN keep up the counter never reaches the
    /// limit and not one instruction of this changes what happens.
    gpu_in_flight: std::sync::Arc<std::sync::atomic::AtomicU32>,
    /// How many submits may be in flight before a present declines to make another. `0`
    /// disables the bound entirely (`VITASLOP_GPU_QUEUE_DEPTH=0`), which is the arm that
    /// restores the old unbounded behaviour for an A/B.
    ///
    /// Two, not one: at one the CPU and GPU cannot overlap at all - every frame waits for the
    /// previous to finish before it starts encoding, which halves throughput on a device that
    /// was keeping up fine. Two lets one frame be encoded while one is executing, which is the
    /// pipelining a renderer wants, and stops there.
    queue_depth_limit: u32,
    /// >>> WHETHER THE BOUND IS ARMED AT ALL: presents remaining in which it may decline.
    ///
    /// # THE BOUND WAS ARMED ALWAYS, AND IT THROTTLED A HEALTHY RUN TO A THIRD OF ITS RATE
    /// MEASURED on the user's phone, one gameplay window, with the bound at its default of 2:
    /// GPU execution **3.9 ms** a frame against a 19.4 ms period (a timestamp query, so it is
    /// the GPU's own clock), `arena write 0.2 ms`, worst `write_buffer` of the entire run
    /// **0.6 ms for 288 KB** - and **908 presents DECLINED**, `0.35 presents/tick`, the page's
    /// own overlay reading *"95% of the frames the emulator computed were DISCARDED
    /// unpresented"*. There was no backlog. The bound invented one.
    ///
    /// It was reading `on_submitted_work_done`, which on that same window says **897 ms**.
    /// Against 3.9 ms of measured GPU work that number cannot be the GPU being behind - it is
    /// how long the promise takes to be DISPATCHED on a worker thread busy running the guest.
    /// The panel has always warned that the latency "CANNOT separate GPU time from callback
    /// latency"; the depth counter is built on the same promise and inherits the same defect.
    ///
    /// So the bound now arms on the PATHOLOGY, not on a proxy for it: a `queue.write_buffer`
    /// that BLOCKS. No copy of a few hundred KB costs milliseconds, so a write above
    /// [`STALL_WRITE_US`] means the thread is waiting for the staging ring to retire, which is
    /// the failure that froze the page. One such write arms the bound for [`STALL_ARM_PRESENTS`]
    /// presents; a run that never blocks never declines a frame, which is what the measurement
    /// above says a healthy run looks like.
    stall_armed_for: u32,
    /// Consecutive presents declined for queue depth. Two jobs, and the second is the reason
    /// it is a count and not a flag.
    ///
    /// >>> A CALLBACK THAT NEVER ARRIVES MUST NOT BE A BLACK SCREEN FOREVER. `on_submitted_work_done`
    /// is a promise, and a promise that is dropped, or a device that stops retiring work,
    /// leaves the counter high with nothing to bring it down - and every present after that
    /// declines, forever, silently. So a long enough run of declines OVERRIDES the bound and
    /// says so. It is a safety valve, not a policy: on a healthy device it never fires,
    /// because a decline is followed by a tick in which the callback lands.
    backpressure_skips: u32,
    /// Declines this run, for the panel. Cumulative: the question a reader asks is "is this
    /// device being throttled at all", which a windowed count answers only by accident.
    backpressure_skips_total: u64,
    /// How many times a blocking write ARMED the bound this run. Reported beside the declines
    /// because the two answer different questions: this says the pathology occurred at all, the
    /// declines say what the bound did about it. Zero arms with a healthy rate is the shape of a
    /// device that never needed the bound.
    stall_arms_total: u64,
    /// Presents since the run started. NOT `split.presents`, which `take_split` resets every
    /// diagnostics window - a probe cadence driven off that one restarts at zero each window,
    /// so it fires on the same relative frame forever and every report is labelled "frame 0".
    presents_total: u64,
    /// >>> THE WRITEBACK AGE BOUND: a present DECLINES while the oldest render-target copy
    /// still in flight is older than this many ms (`VITASLOP_RTT_WRITEBACK_MAX_AGE_MS`,
    /// DEFAULT 0 = OFF - an arm for the phone, see the last paragraph).
    ///
    /// MEASURED on the desktop browser with `VITASLOP_RTT_WRITEBACK_DELAY_MS`: a baseball title's
    /// auto-exposure loop reads a target it rendered itself and is correct with its pixels up to
    /// 200 ms old, and WASHES the whole picture out at 400 ms (frame mean 149,142,132 ->
    /// 247,214,124) - the phone's exact look, on a device whose GPU runs at 239% of its period
    /// and whose 8-slot ring still skipped 59% of copies. A frame queued behind that backlog
    /// is worse than no frame: it deepens the queue every copy waits in. So the bound reads the
    /// ONE latency that decides the picture, the copies' own age - never
    /// `on_submitted_work_done`, whose dispatch alone read 897 ms on the phone (see
    /// `stall_armed_for`). A healthy run never reaches it: desktop ~7 ms, and a phone-cost CPU
    /// (`VITASLOP_SLOW_FRAME_US=25000`) ~120-130 ms.
    ///
    /// >>> OFF BY DEFAULT, BECAUSE ON THE DESKTOP IT DECLINED FRAMES AND FED NOTHING. At 150 it
    /// declined ~70-160 presents in a row of a healthy run's paced play (a ~2 s freeze at the
    /// swing) and ~4 s at boot, and the copy it waited on did NOT land while it declined: the
    /// `rtt writeback STUCK` report shows a map requested and unanswered for 3.7 s across the
    /// declines. A timer turn per tick (null) and an empty submit per decline (null) did not
    /// unstick it either. Whether it helps a device whose queue is genuinely deep is a phone
    /// question; the age line above is what that run must be read by.
    wb_max_age_ms: f64,
    /// Consecutive presents declined by `wb_max_age_ms`, capped by `BACKPRESSURE_SKIP_CAP` so a
    /// map callback that never lands cannot stop the picture; and the run's total, for the panel.
    wb_age_skips: u32,
    wb_age_skips_total: u64,
    /// Per target the bound declined on: `(declines, worst age ms, copies in flight then)`.
    wb_age_why: std::collections::BTreeMap<(u32, u32, u32), (u64, f64, usize)>,
    /// >>> THE GPU BUDGET: a present costs the GPU milliseconds the newest timestamp query
    /// >>> measured for a frame, and is made only when that much wall time has accrued.
    ///
    /// # THE QUEUE GREW WITHOUT BOUND ON A GPU THAT COULD NOT KEEP UP, AND IT HUNG THE PHONE
    /// MEASURED on the user's phone (2026-09-23e, this build): a football title `GPU WORK-DONE LATENCY
    /// 7085 ms`, a baseball title `1442.9 ms`, with the depth bound `ARMED 0 time(s)` - the whole phone
    /// stopped responding and the browser had to be killed. The GPU's own clock read 27.4 ms
    /// of a 34.5 ms period (one 960x544 pass, 735 draws, 28 ms of it): a device running at its
    /// ceiling, so any heavier scene outruns it and every frame after queues behind.
    ///
    /// The depth bound could not see it: it arms only on a BLOCKED `write_buffer`, because the
    /// work-done promise it would otherwise read is dispatched hundreds of ms late on a busy
    /// worker (897 ms against 3.9 ms of GPU work on a healthy run - see `stall_armed_for`).
    /// The timestamp query has neither problem: it is the GPU's own clock. And the one way it
    /// is wrong helps: under a backlog the FIRST pass of a frame absorbs the queue wait, so the
    /// measured cost INFLATES exactly while the queue is deep - the budget throttles harder
    /// then, and lets go as the queue drains.
    ///
    /// On a device that keeps up (desktop ~4 ms of a 16.7 ms period, the healthy phone run
    /// 3.9 of 19.4) credit always exceeds the cost and not one present is declined.
    /// `VITASLOP_GPU_BUDGET=0` is the arm back.
    gpu_budget: bool,
    gpu_credit_ms: f64,
    gpu_credit_at: f64,
    /// The measurement sequence last seen, and the wall time it last moved. A readback stuck
    /// behind the queue is itself the backlog - see `GPU_STALE_MS`.
    gpu_seen_seq: u64,
    gpu_seq_at: f64,
    /// Wall time the timestamp readback now in flight was first seen in flight, or 0 when none
    /// is - the clock the STALE rule runs on. See the check in `present`.
    ts_pending_at: f64,
    /// Consecutive declines (capped by `BACKPRESSURE_SKIP_CAP`) and the run's total.
    gpu_budget_skips: u32,
    gpu_budget_skips_total: u64,
    /// Pipelines `createRenderPipelineAsync` is still compiling, held ACROSS presents, and the
    /// consecutive / run-total presents declined to wait for them. See `warm_pipelines`.
    pipes_in_flight: vitaslop_platform::gpu::PipelineWarm,
    /// When the current run of declines began (0 = none running) - see `pipe_defer_max_ms`.
    pipe_defer_since: f64,
    pipe_defer_skips_total: u64,
    pipe_defer_waits: u64,
    /// >>> THE FEEDBACK HALF OF THE BUDGET: `(wall ms, worker_yielded_ms())` at every present's
    /// submit whose work-done callback has not fired yet, oldest first (callbacks resolve in
    /// submit order). The lag is judged on the second - see the check in `present`.
    ///
    /// The timestamp estimate alone is FEED-FORWARD and it runs the GPU at 100% of what it
    /// measures, so any GPU work it does not measure - the browser compositing the canvas, the
    /// write-back copies, a tiler's resolves - accrues as a backlog that never drains.
    /// MEASURED (`ec1-burn`, a baseball title's intro, desktop browser with the slow-GPU rig): timestamps read
    /// 28 ms a frame, a present every ~29 ms was admitted, and the work-done latency climbed to
    /// 1,568 ms; the phone's own diag of that title read 35.6 ms measured against a 42 ms period - 85%
    /// busy by the GPU's clock - and a 14,149 ms queue. The oldest unfinished submit's AGE is
    /// the queue itself, measured rather than estimated. See `GPU_LAG_MS`.
    gpu_submits: std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<(f64, f64)>>>,
    /// Presents declined by the lag rule alone, for the panel.
    gpu_lag_skips_total: u64,
    /// What each LAG decline saw, for the panel: `(declines, max depth, min/max measured GPU ms,
    /// max yielded age ms, first/last guest frame)` - so a decline says whether its queue could
    /// be GPU work at all.
    gpu_lag_seen: (u64, usize, f64, f64, f64, u64, u64),
    /// `VITASLOP_GPU_BURN=<n>`: the desktop test rig - see `GxmRenderer::gpu_burn`.
    gpu_burn: u32,
    /// >>> EARLY COMPLETIONS, per panel window: the GPU work the budget above does NOT gate.
    /// An early batch renders every offscreen scene of the frame so far, at the guest's own GPU
    /// wait, whether or not the frame is ever presented. See `EarlyCompleter for LivePlayback`.
    early: EarlyStats,
    /// Set by the device-lost callback installed in [`LivePlayback::new`]. `Some` means every
    /// GPU object this renderer holds is invalid and the run is over - see that callback.
    lost: std::sync::Arc<std::sync::Mutex<Option<String>>>,
    /// The surface's configuration, kept so a recoverable acquire failure can apply it again.
    surface_config: wgpu::SurfaceConfiguration,
    /// The worker's canvas, kept so a present can RESIZE it to the device-pixel size the page
    /// measured (`OUTPUT_SIZE`); `None` on the main-thread path, which keeps 960x544.
    offscreen: Option<web_sys::OffscreenCanvas>,
    /// The 960x544 stage and the pass that scales it to the canvas - see `present_scale`.
    scaler: present_scale::Scaler,
    /// Consecutive presents that produced no surface texture. A handful is ordinary (a
    /// reconfigure takes effect on the next frame, a tab is occluded); a run of them is a
    /// swapchain that is never coming back, and continuing past it is the black screen this
    /// whole mechanism exists to refuse.
    acquire_failures: u32,
    /// Whether the surface was occluded at the last acquire, so the report fires on the EDGE.
    occluded: bool,
}

/// See `LivePlayback::early`. Window counters, cleared by the panel read.
#[derive(Default, Clone, Copy)]
struct EarlyStats {
    batches: u64,
    scenes: u64,
    draws: u64,
    /// Wall ms spent before the submit (a present's copy of a batch target still in flight).
    pre_wait_ms: f64,
    /// Wall ms from the submit to the batch's readbacks landing - GPU backlog + this batch.
    post_wait_ms: f64,
    worst_ms: f64,
    gave_up: u64,
    /// Batches whose targets produced no readback to wait on (so no GPU round trip at all).
    unwaited: u64,
}

/// Consecutive queue-depth declines after which the bound overrides itself - see
/// [`LivePlayback::backpressure_skips`].
///
/// Sixty is about a second of ticks. Long enough that no real burst of GPU work reaches it (a
/// backlog that deep would have to survive a second of the thread doing nothing but yielding,
/// which is exactly when a queue drains), short enough that a dropped promise costs a second
/// of picture rather than the rest of the run.
const BACKPRESSURE_SKIP_CAP: u32 = 60;

/// Wall milliseconds with no new GPU timestamp after which a GPU measured HEAVY is taken to be
/// behind - see `LivePlayback::gpu_budget`. A readback is one round trip, so a second without
/// one is a queue, not a slow callback.
///
/// WALL TIME, NOT PRESENTS: it was 30 presents, and the desktop browser's fast-forward presents
/// many times a real frame, so 30 of them passed in a fraction of a second and a HEALTHY run
/// declined 110 presents at the hand-off out of fast-forward (`burnab2` bb-none, f3435-3570).
const GPU_STALE_MS: f64 = 1000.0;

/// `VITASLOP_TS_DELAY_MS`: a test rig - see where it holds the poll in `present`.
fn ts_delay_ms() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        vitaslop_runtime::knobs::var("VITASLOP_TS_DELAY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0.0)
    })
}

/// `VITASLOP_GPU_STALE_OLD=1`: the stale rule as it was - see the check in `present`.
fn gpu_stale_old() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| vitaslop_runtime::knobs::var("VITASLOP_GPU_STALE_OLD").as_deref().map(str::trim) == Ok("1"))
}

/// A frame costing less GPU than this is never held on a stale readback: a light frame cannot
/// be the backlog, and a late callback on a light frame is the dispatch latency the depth bound
/// learned not to trust.
const GPU_HEAVY_MS: f64 = 10.0;

/// A present is declined while the oldest present-submit the GPU has not reported finished is
/// older than this - see `LivePlayback::gpu_submits`. A healthy desktop run's work-done latency
/// is 17-61 ms (`ec1-none`, 113 windows, FIFO at 60 Hz), so this never binds there; on a device
/// behind by a second it holds the queue near this depth instead of letting it reach 14 s.
const GPU_LAG_MS: f64 = 150.0;

thread_local! {
    /// Total wall ms this worker has spent YIELDED at the live loop's tick await - the only
    /// time a work-done callback can be delivered to it. See the lag check in `present`.
    static WORKER_YIELDED_MS: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
}

fn worker_yielded_ms() -> f64 {
    // Under SMP the run worker also yields inside `run_frames` and `serve_for`, which count
    // themselves (`smp::yielded_ms`); the live loop then adds only what it awaits directly.
    WORKER_YIELDED_MS.with(|y| y.get()) + smp::yielded_ms()
}

/// ...and only while at least this many present-submits are unfinished - see the lag check.
const GPU_LAG_DEPTH: usize = 3;

/// A `queue.write_buffer` at or above this many MICROSECONDS is taken as a BLOCKING call and
/// arms the queue-depth bound. See [`LivePlayback::stall_armed_for`].
///
/// Four milliseconds. The two populations measured on the user's phone are not close together:
/// a healthy run's worst write over an ENTIRE RUN was 0.6 ms for 288 KB, and a stalled one's
/// were 212 ms for 330 KB and 1397 ms for 339 KB. Anything in between is not a copy - the same
/// bytes move in well under a millisecond - so the threshold only has to sit above the noise,
/// and putting it at 4 ms leaves the healthy population a factor of six of headroom.
const STALL_WRITE_US: u64 = 4_000;

/// How many presents one blocking write may decline.
///
/// # ONE. A FIXED SENTENCE COSTS FRAMES THE PATHOLOGY NEVER ASKED FOR.
/// This was 180 presents - a burst-riding window - and MEASURED on the user's phone, one
/// gameplay run: a SINGLE `queue.write_buffer` blocked 117.8 ms (`ARMED 1 time(s) this run`),
/// and the sentence that followed it `DECLINED 215 present(s)`. The run's whole shortfall was
/// that decline list - 2831 guest frames, 2615 presented - and the page's own overlay read
/// *"38% of the frames the emulator computed were DISCARDED unpresented"* while the GPU's OWN
/// timestamp query read **4.1 ms a frame against a 17.2 ms period** and no second write ever
/// blocked. The GPU was never behind. The sentence was.
///
/// The reason a fixed sentence cannot be right is in `gpu_in_flight`: the depth counter comes
/// down on `on_submitted_work_done`, whose DISPATCH on a worker busy running the guest is late
/// by far more than the GPU's execution. Armed, the depth therefore reads at the limit most
/// ticks whatever the GPU is doing, so the length of the sentence IS the number of frames lost.
///
/// So a stall now buys exactly what a stall needs and nothing more: ONE declined present. That
/// present's tick is a whole turn of the event loop with no encode and no submit, which is the
/// thing that lets the staging ring retire. If the ring is still not retiring, the NEXT frame's
/// write blocks again and arms again - measured, not assumed - and the run settles at whatever
/// rate the device can actually hold, one observation at a time. An isolated burst costs one
/// frame. [[vitaslop-a-throttle-must-arm-on-its-own-pathology]]
const STALL_ARM_PRESENTS: u32 = 1;

/// How far a call to [`LivePlayback::present`] got.
///
/// >>> IT IS A RETURN VALUE BECAUSE SKIPPING A FRAME AND LOSING THE DEVICE USED TO BE THE
/// >>> SAME LINE OF CODE. `get_current_texture` was matched as "Success or Suboptimal, else
/// `return`", which is right for a timeout and catastrophic for the other three: `Outdated`
/// needs the surface configured again (it never recovers on its own, so the canvas stays
/// black for the rest of the run), `Lost` needs the same or is fatal, and `Validation` is a
/// bug in this renderer that nothing would ever have printed.
#[derive(Debug, PartialEq, Eq)]
enum PresentOutcome {
    /// A frame was encoded, submitted and presented.
    Presented,
    /// No surface texture this frame, for a reason that legitimately passes: the tab is
    /// occluded, the acquire timed out, or the surface was just reconfigured. Counted.
    Skipped,
    /// The renderer cannot draw again. The run must stop and say this.
    Fatal(String),
}

/// >>> THE WORST FLAT-SATURATED FRAME THIS RUN HAS PRESENTED, kept for the panel.
///
/// # A FLICKER CANNOT BE REPORTED BY A SNAPSHOT
/// The user's stray flat shapes are a ONE-FRAME event on a device that cannot be sampled: the
/// browser harness manages six screenshots in a 3,600-frame window, and a dump is taken minutes
/// after the thing was seen. A panel line describing the CURRENT frame therefore has almost no
/// chance of describing the defect, for the same reason a windowed maximum could not survive a
/// hang [[vitaslop-a-count-needs-its-window]].
///
/// So this never resets: whatever the run's worst frame was, by the share of it covered by a
/// single vivid colour, is still named when the user takes a dump afterwards. That is what
/// turns "I see flickering" into a frame number and a colour.
///
/// The three worst are kept rather than one, because a single outlier could be a legitimate
/// full-screen effect (a flash, a fade through a hue) and three separated frames at the same
/// colour is a different claim entirely.
type VividWhere = [[u8; 8]; 6];
static WORST_VIVID: std::sync::Mutex<Vec<(u64, f64, (usize, usize, usize), VividWhere)>> =
    std::sync::Mutex::new(Vec::new());

/// The previous probed frame's vivid histogram, so the current one can be DIFFERENCED against
/// it. See the call site: the measure is a colour that appeared, not the frame's biggest.
static PREV_VIVID: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());

/// Offer one probed frame to [`WORST_VIVID`].
fn note_vivid_frame(frame: u64, share: f64, rgb: (usize, usize, usize), map: VividWhere) {
    // >>> A CHANGE THAT COVERS THE WHOLE FRAME IS A CUT, AND A CUT IS NOT THIS DEFECT.
    //
    // The stray shape is a SHAPE: a run of adjacent cells with the rest of the frame untouched.
    // A cut, a fade or a full-screen flash moves every cell, and because it moves the most
    // pixels it wins every ranking that does not exclude it - which is what a browser run
    // demonstrated, three times over. So a frame whose map is nearly full is dropped here
    // rather than being allowed to crowd out the frames this exists to find.
    let filled = map.iter().flatten().filter(|n| **n > 0).count();
    if filled * 10 >= map.len() * map[0].len() * 8 {
        return;
    }
    let mut w = WORST_VIVID.lock().unwrap_or_else(|e| e.into_inner());
    w.push((frame, share, rgb, map));
    w.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    w.truncate(3);
}

/// The panel line, or `None` if no frame has been probed.
fn vivid_report() -> Option<String> {
    let w = WORST_VIVID.lock().unwrap_or_else(|e| e.into_inner());
    if w.is_empty() {
        return None;
    }
    // Each cell of the 8x6 map is how much of that eighth-by-sixth of the screen the colour
    // covered, as a single character: a stray shape draws a solid block of `#`, an effect
    // spread over the frame draws a wash of `.`, and a cut fills every cell.
    let cell = |n: u8| match n {
        0 => '.',
        1..=60 => '-',
        61..=140 => '+',
        _ => '#',
    };
    let worst: Vec<String> = w
        .iter()
        .map(|(f, s, (r, g, b), map)| {
            // Each cell counts pixels out of (960/8)x(544/6) = 120x90 = 10,800, so scale to
            // 0..255 before bucketing it into a character.
            let rows: Vec<String> = map
                .iter()
                .map(|row| {
                    row.iter().map(|n| cell(*n)).collect::<String>()
                })
                .collect();
            format!("frame {f}: {s:.1}% of it is rgb({r},{g},{b})
      {}", rows.join("
      "))
        })
        .collect();
    Some(format!(
        "the THREE biggest SUDDEN APPEARANCES of a vivid colour this run has presented - for each frame, the colour that gained the most screen against the PREVIOUS probed frame: {}. >>> WHAT TO READ: this is a measure of CHANGE, so a title's own art contributes nothing however saturated it is - the stage was already there. Ordinary motion, a camera cut or a fade moves a few per cent. A single frame where one vivid colour appears over a tenth or more of the screen, especially a saturated primary, is the stray flat shape, and its FRAME NUMBER is what a repro needs. It never resets, so it survives a defect seen minutes before the dump was taken. It only sees frames the PRESENT PROBE sampled - `VITASLOP_PRESENT_PROBE=1` samples every present and must be set BEFORE the title starts, because it changes the surface usage at configuration time.",
        worst.join("
    ")
    ))
}

/// Sample every OFFSCREEN TARGET of a frame and describe how bright each one is.
///
/// # Why the presented surface is not enough
/// A frame is a chain: the world and its intermediates render into offscreen targets and a
/// final pass composites them. When the finished picture is wrong, the surface says only that
/// - and every pass in the chain produces the same symptom in the composite. The native oracle
/// answers this with `VITASLOP_GPU_CHAIN_DIR`, which writes a PNG per target; the browser has
/// no filesystem, and the defect being chased here (a world that goes pure white while the UI
/// survives) reproduces in the BROWSER and not, so far, anywhere a PNG can be written.
///
/// The other route was tried first and cannot work: `VITASLOP_GXP_SOLID` paints every
/// recompiled draw magenta, but the frame's last pass is a fullscreen composite that is itself
/// recompiled, so the whole screen comes back magenta and names nothing. That is recorded in
/// the notes as a trap and it caught this session anyway.
///
/// Only a small corner of each target is copied - brightness is the question, not the image -
/// so the whole probe is a few tens of kilobytes however many targets a frame has.
struct TargetProbe {
    /// One staging buffer per target address, kept across frames.
    bufs: std::collections::HashMap<u32, (wgpu::Buffer, std::sync::Arc<std::sync::atomic::AtomicBool>)>,
    /// The targets copied on the frame in flight: `(address, width, height)` of the REGION.
    pending: Vec<(u32, u32, u32)>,
    awaiting_submit: bool,
    frame: u64,
}

/// The edge of each sampled tile. 64 * 4 bytes is exactly the 256-byte row alignment WebGPU
/// requires for a texture-to-buffer copy, so no padding arithmetic is needed.
const TARGET_PROBE_EDGE: u32 = 64;

/// How many tiles are sampled per target, spread across its INTERIOR.
///
/// # Why one corner is not a sample
/// The first version copied a single 64x64 tile from each target's top-left, and it named the
/// 1024x1024 target as pure white - which it is, in that corner, on BOTH engines: it is a
/// shadow map and its corner is empty far-plane. Whole-image, the same target is 126.5 mean /
/// 49.6% white. A corner reading would have identified an innocent pass as the cause of the
/// white-out, confidently, with a number attached.
///
/// Four tiles at the quarter points sample where a render target actually has content. It is
/// still a sample and not the image - a target could be white only between the tiles - but it
/// cannot be fooled by one empty margin, which is the failure that actually happened.
const TARGET_PROBE_TILES: u32 = 4;

impl TargetProbe {
    fn new() -> TargetProbe {
        TargetProbe {
            bufs: std::collections::HashMap::new(),
            pending: Vec::new(),
            awaiting_submit: false,
            frame: 0,
        }
    }

    /// Whether a new cycle may start: the previous one's buffers must have been read AND
    /// UNMAPPED by [`Self::take_report`] first.
    ///
    /// # This guard was missing and it broke the instrument outright
    /// [`PresentProbe`] has always had its `in_flight` flag; this one re-used the same
    /// per-target buffers with nothing stopping a second copy being encoded into a buffer whose
    /// first map was still outstanding. WebGPU refuses that, and it refuses the WHOLE SUBMIT:
    /// `[Buffer "target-probe"] used in submit while mapped`, once per present, and the run
    /// never renders a live frame at all.
    ///
    /// It needs a guard of its own rather than riding on the present probe's because the two
    /// cycles do not drain together: this one holds ONE BUFFER PER RENDER TARGET and
    /// `take_report` waits for all of them, so at `VITASLOP_PRESENT_PROBE=1` the present probe
    /// is idle again long before these are. MEASURED on the fighting title in desktop Chrome -
    /// the flat-colour detector the notes prescribe for its flicker could not take a single
    /// frame. An instrument that kills the run it is watching is worse than no instrument.
    fn wants(&self) -> bool {
        self.pending.is_empty() && !self.awaiting_submit
    }

    /// Copy a corner of every target. Call before the submit that carries `encoder`, and only
    /// when [`Self::wants`] says the previous cycle has been drained.
    fn capture(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        targets: &[(u32, &wgpu::Texture, u32, u32)],
        frame: u64,
    ) {
        if !self.wants() {
            return;
        }
        self.frame = frame;
        let row = TARGET_PROBE_EDGE * 4;
        let tile_bytes = (row as u64) * (TARGET_PROBE_EDGE as u64);
        for &(addr, tex, w, h) in targets {
            let cw = w.min(TARGET_PROBE_EDGE);
            let ch = h.min(TARGET_PROBE_EDGE);
            if cw == 0 || ch == 0 {
                continue;
            }
            let entry = self.bufs.entry(addr).or_insert_with(|| {
                (
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("target-probe"),
                        size: tile_bytes * TARGET_PROBE_TILES as u64,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    }),
                    std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                )
            });
            entry.1.store(false, std::sync::atomic::Ordering::Relaxed);
            // Four tiles at the quarter points, clamped so each one fits inside the target.
            // The tile offsets are whole multiples of `tile_bytes`, itself a multiple of the
            // 256-byte copy alignment, so no offset arithmetic can violate it.
            let origins = [(w / 4, h / 4), (3 * w / 4, h / 4), (w / 4, 3 * h / 4), (3 * w / 4, 3 * h / 4)];
            for (i, (ox, oy)) in origins.iter().enumerate() {
                let x = (*ox).min(w.saturating_sub(cw));
                let y = (*oy).min(h.saturating_sub(ch));
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &entry.0,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: tile_bytes * i as u64,
                            bytes_per_row: Some(row),
                            rows_per_image: Some(TARGET_PROBE_EDGE),
                        },
                    },
                    wgpu::Extent3d { width: cw, height: ch, depth_or_array_layers: 1 },
                );
            }
            self.pending.push((addr, cw, ch));
        }
        self.awaiting_submit = !self.pending.is_empty();
    }

    /// Request the maps, AFTER the submit. See `PresentProbe::begin_map` for why this cannot
    /// be folded into `capture`.
    fn begin_map(&mut self) {
        if !self.awaiting_submit {
            return;
        }
        self.awaiting_submit = false;
        for (addr, _, _) in &self.pending {
            if let Some((buf, ready)) = self.bufs.get(addr) {
                let ready = ready.clone();
                buf.slice(..).map_async(wgpu::MapMode::Read, move |_| {
                    ready.store(true, std::sync::atomic::Ordering::Relaxed);
                });
            }
        }
    }

    /// Describe every target whose copy has landed, brightest first.
    fn take_report(&mut self, swizzle_bgra: bool) -> Option<String> {
        if self.pending.is_empty() || self.awaiting_submit {
            return None;
        }
        let all_ready = self.pending.iter().all(|(a, _, _)| {
            self.bufs
                .get(a)
                .is_some_and(|(_, r)| r.load(std::sync::atomic::Ordering::Relaxed))
        });
        if !all_ready {
            return None;
        }
        let mut rows: Vec<(f64, String)> = Vec::new();
        for (addr, cw, ch) in std::mem::take(&mut self.pending) {
            let Some((buf, _)) = self.bufs.get(&addr) else { continue };
            let (mut sum, mut white, mut n) = (0u64, 0u64, 0u64);
            if let Ok(view) = buf.slice(..).get_mapped_range() {
                let tile = (TARGET_PROBE_EDGE as usize) * 4 * (TARGET_PROBE_EDGE as usize);
                for t in 0..TARGET_PROBE_TILES as usize {
                    for y in 0..ch as usize {
                        let base = t * tile + y * (TARGET_PROBE_EDGE as usize) * 4;
                        for x in 0..cw as usize {
                            let p = &view[base + x * 4..base + x * 4 + 4];
                            let (r, g, b) =
                                if swizzle_bgra { (p[2], p[1], p[0]) } else { (p[0], p[1], p[2]) };
                            sum += ((r as u32 * 54 + g as u32 * 183 + b as u32 * 19) >> 8) as u64;
                            if r > 250 && g > 250 && b > 250 {
                                white += 1;
                            }
                            n += 1;
                        }
                    }
                }
            }
            buf.unmap();
            let mean = sum as f64 / n.max(1) as f64;
            rows.push((
                mean,
                format!(
                    "  {addr:#x}  mean {mean:6.1}  white {:5.1}%",
                    white as f64 * 100.0 / n.max(1) as f64
                ),
            ));
        }
        if rows.is_empty() {
            return None;
        }
        rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut out = format!(
            "frame {}: {TARGET_PROBE_TILES} interior {TARGET_PROBE_EDGE}x{TARGET_PROBE_EDGE} \
             tiles of every offscreen target, brightest first. A target reading ~255 mean / \
             ~100% white is where the white ENTERS the chain; the ones below it are downstream. \
             NOTE this is a sample, not the image - compare a suspect against the SAME tiles of \
             a native `VITASLOP_GPU_CHAIN_DIR` dump before believing it.\n",
            self.frame
        );
        for (_, line) in rows {
            out.push_str(&line);
            out.push('\n');
        }
        Some(out)
    }
}

/// What a playbook's pixel cues read: the presented surface, copied on the frame's own encoder
/// while `playbook::wants_pixels` holds, mapped after the submit and handed to
/// the engine (`on_frame_pixels`) on the present that finds the map done.
///
/// ONE copy in flight at a time, so a reading is the newest the GPU has finished, a frame or two
/// behind the present - the latency a playbook's boxes are sized for (a cue fires when a moving
/// marker ENTERS a box, and the box sits short of the target). A desktop headless run reads its
/// rendered frame synchronously instead.
struct PixelTap {
    buffer: Option<wgpu::Buffer>,
    bytes_per_row: u32,
    size: (u32, u32),
    ready: std::sync::Arc<std::sync::atomic::AtomicBool>,
    in_flight: bool,
    awaiting_submit: bool,
}

impl PixelTap {
    fn new() -> PixelTap {
        PixelTap {
            buffer: None,
            bytes_per_row: 0,
            size: (0, 0),
            ready: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            in_flight: false,
            awaiting_submit: false,
        }
    }

    /// Queue the copy of `texture` on `encoder`, BEFORE the present. Skipped while one is in flight.
    fn capture(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder, texture: &wgpu::Texture) {
        if self.in_flight {
            return;
        }
        let (w, h) = (texture.width(), texture.height());
        // A texture-to-buffer copy needs a 256-byte aligned row.
        let bytes_per_row = (w * 4).div_ceil(256) * 256;
        if self.size != (w, h) || self.buffer.is_none() {
            self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("playbook-pixels"),
                size: u64::from(bytes_per_row) * u64::from(h),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            self.size = (w, h);
            self.bytes_per_row = bytes_per_row;
        }
        let Some(buffer) = self.buffer.as_ref() else { return };
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bytes_per_row), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.in_flight = true;
        self.awaiting_submit = true;
        self.ready.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    /// Request the map AFTER the copy's submit - see `PresentProbe::begin_map` for why it cannot
    /// be earlier.
    fn begin_map(&mut self) {
        if !self.awaiting_submit {
            return;
        }
        self.awaiting_submit = false;
        let Some(buffer) = self.buffer.as_ref() else { return };
        let ready = self.ready.clone();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |_| {
            ready.store(true, std::sync::atomic::Ordering::Relaxed);
        });
    }

    /// A finished read goes to the engine as tightly packed RGBA.
    fn deliver(&mut self, swizzle_bgra: bool) {
        if !self.in_flight || !self.ready.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let Some(buffer) = self.buffer.as_ref() else { return };
        let (w, h) = self.size;
        if let Ok(view) = buffer.slice(..).get_mapped_range() {
            let mut rgba = Vec::with_capacity((w * h * 4) as usize);
            for y in 0..h as usize {
                let row = &view[y * self.bytes_per_row as usize..][..w as usize * 4];
                if swizzle_bgra {
                    for p in row.chunks_exact(4) {
                        rgba.extend_from_slice(&[p[2], p[1], p[0], p[3]]);
                    }
                } else {
                    rgba.extend_from_slice(row);
                }
            }
            drop(view);
            playbook::on_frame_pixels(w, h, &rgba);
        }
        buffer.unmap();
        self.in_flight = false;
    }
}

/// Sample the presented surface and describe it in TEXT.
///
/// # Why a render counter cannot answer "the screen is white"
/// A white screen with a healthy panel - draws recompiled, nothing dropped, no WebGPU error,
/// textures cached, and an fps meter that ticks AFTER `queue.present` - is consistent with two
/// completely different faults: we presented white pixels, or we presented a picture the
/// compositor never showed. Every counter in this file is upstream of the surface, so none of
/// them can tell those apart, and on a phone there is no screenshot tool, no devtools and no
/// pixel to sample by hand. This reads the surface itself, after the frame is encoded, and
/// prints a summary a person can read out of the diagnostics panel.
///
/// It costs a full-surface copy and a buffer map, so it runs once every `every` presents and
/// only when the knob asks. `VITASLOP_PRESENT_PROBE=120` is a reasonable cadence: twice a
/// second at 60 fps, and the copy is 2 MB.
struct PresentProbe {
    /// Sample every N presents. Never zero.
    every: u32,
    /// The staging buffer the surface is copied into (`WIDTH * HEIGHT * 4`).
    buffer: wgpu::Buffer,
    /// `bytes_per_row` for the copy - the surface is `WIDTH` wide and 256-aligned already,
    /// but a wrong assumption here is a validation error rather than a wrong picture, so it
    /// is computed and asserted at construction.
    bytes_per_row: u32,
    /// Set by the map callback when a mapped read is ready. Shared with the callback, which
    /// wgpu requires to be `'static` and thread-safe even on wasm.
    ready: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// A copy is in flight (mapped or awaiting its callback), so no new one may start.
    in_flight: bool,
    /// The copy is encoded but its submit has not happened yet, so the map may not be
    /// requested. See [`PresentProbe::begin_map`].
    awaiting_submit: bool,
    /// The frame the in-flight copy was taken on, for the report.
    in_flight_frame: u64,
    /// `VITASLOP_SHOT_FRAMES=<f>,<f>,...`: GUEST frames to photograph, oldest first - the first
    /// present at or past each one is copied (full size) and posted as a `presentshot` line.
    /// The device runner's `params.shots` arrive here: its canvas `convertToBlob` fails on the
    /// phone (`NotReadableError`, 15 of 15 shots in jobs 061/062), and this copy is taken
    /// before the present, where the surface is still ours to read.
    shots: std::collections::VecDeque<u64>,
    /// The in-flight copy was asked for by `shots` (full-size picture, guest frame label).
    shot_now: bool,
}

impl PresentProbe {
    fn new(device: &wgpu::Device, every: u32, shots: std::collections::VecDeque<u64>) -> PresentProbe {
        // WebGPU requires a 256-byte aligned `bytes_per_row` for a texture-to-buffer copy.
        // 960 * 4 = 3840 = 15 * 256, so the surface needs no padding - but the ALIGNMENT is
        // the rule, not the coincidence, so it is rounded explicitly and the buffer sized
        // from the rounded value. A hard-coded 3840 would silently corrupt every row the day
        // the surface stops being 960 wide.
        let bytes_per_row = (WIDTH * 4).div_ceil(256) * 256;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present-probe"),
            size: (bytes_per_row as u64) * (HEIGHT as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        PresentProbe {
            every: every.max(1),
            buffer,
            bytes_per_row,
            ready: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            in_flight: false,
            awaiting_submit: false,
            in_flight_frame: 0,
            shots,
            shot_now: false,
        }
    }

    /// Should this present be sampled? `frame` is the guest frame, for `shots`.
    fn wants(&self, presents: u64, frame: u64) -> bool {
        !self.in_flight
            && ((presents > 0 && presents.is_multiple_of(self.every as u64)) || self.shots.front().is_some_and(|&f| frame >= f))
    }

    /// Queue the copy. Call with the encoder that is about to be submitted, BEFORE
    /// `present` - the surface texture is not readable once presented.
    fn capture(&mut self, encoder: &mut wgpu::CommandEncoder, texture: &wgpu::Texture, frame: u64, guest_frame: u64) {
        self.shot_now = self.shots.front().is_some_and(|&f| guest_frame >= f);
        while self.shots.front().is_some_and(|&f| guest_frame >= f) {
            self.shots.pop_front();
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.bytes_per_row),
                    rows_per_image: Some(HEIGHT),
                },
            },
            wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
        );
        self.in_flight = true;
        self.awaiting_submit = true;
        self.in_flight_frame = if self.shot_now { guest_frame } else { frame };
        self.ready.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    /// Request the map, AFTER the encoder carrying the copy has been submitted.
    ///
    /// # Why this cannot be folded into `capture`
    /// It was, and the probe then reported a 100% pure black surface on a frame that was
    /// demonstrably rendering. `map_async` resolves against the buffer as the queue knows it
    /// at the moment of the call; asking before the copy is submitted returns the buffer's
    /// prior contents, which for a never-written staging buffer is zeros. The failure is
    /// perfectly quiet - a valid map, a full buffer, every byte zero - and it reads exactly
    /// like the defect the probe was built to diagnose. An instrument whose failure mode
    /// imitates its subject has to be ordered correctly by construction, so the submit
    /// boundary is now a separate call that cannot be skipped without leaving `awaiting_submit`
    /// set and the probe visibly stuck.
    fn begin_map(&mut self) {
        if !self.awaiting_submit {
            return;
        }
        self.awaiting_submit = false;
        let ready = self.ready.clone();
        self.buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            // A failed map must not leave the probe stuck in flight forever; it is flagged
            // ready and the reader reports the failure rather than silently sampling nothing.
            let _ = r;
            ready.store(true, std::sync::atomic::Ordering::Relaxed);
        });
    }

    /// If a mapped read is ready, describe it and release the buffer. Returns the report.
    fn take_report(&mut self, swizzle_bgra: bool) -> Option<String> {
        if !self.in_flight || !self.ready.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        // A map that FAILED still flags ready (see the callback), so the failure has to be
        // reported here rather than read as an empty sample. Silence would look exactly like
        // a probe that ran and found nothing worth saying.
        let text = match self.buffer.slice(..).get_mapped_range() {
            Ok(view) => {
                // `VITASLOP_PRESENT_SHOT=1`: the sampled surface itself, half size, RGB, as a
                // `presentshot` console line (base64) - a device-runner live job forwards it, so
                // the desktop SEES the phone's picture. The canvas cannot be read back from JS
                // once presented; this copy is taken before the present.
                if self.shot_now || vitaslop_runtime::knobs::flag("VITASLOP_PRESENT_SHOT") {
                    // A requested shot is FULL size: a picture judged for crispness or a thin
                    // stray line cannot be judged from every other pixel.
                    let k = if self.shot_now { 1 } else { 2 };
                    let (w, h) = (WIDTH as usize / k, HEIGHT as usize / k);
                    let mut rgb = Vec::with_capacity(w * h * 3);
                    for y in 0..h {
                        let row = &view[(k * y) * self.bytes_per_row as usize..];
                        for x in 0..w {
                            let p = &row[4 * k * x..4 * k * x + 4];
                            if swizzle_bgra {
                                rgb.extend_from_slice(&[p[2], p[1], p[0]]);
                            } else {
                                rgb.extend_from_slice(&[p[0], p[1], p[2]]);
                            }
                        }
                    }
                    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                    let mut enc = String::with_capacity(rgb.len() * 4 / 3 + 4);
                    for c in rgb.chunks(3) {
                        let n = (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
                        for k in 0..4 {
                            if k <= c.len() {
                                enc.push(B64[((n >> (18 - 6 * k)) & 63) as usize] as char);
                            } else {
                                enc.push('=');
                            }
                        }
                    }
                    web_sys::console::log_1(&JsValue::from_str(&format!("presentshot f{} {w}x{h} {enc}", self.in_flight_frame)));
                }
                let text =
                    Self::describe(&view, self.bytes_per_row, self.in_flight_frame, swizzle_bgra);
                drop(view);
                self.buffer.unmap();
                text
            }
            Err(e) => format!(
                "presented frame {}: the surface readback FAILED to map ({e}), so this window \
                 says nothing about what was presented",
                self.in_flight_frame
            ),
        };
        self.in_flight = false;
        Some(text)
    }

    /// Turn the presented pixels into something readable on a phone.
    ///
    /// Three things, because each answers a different question the others cannot:
    /// the WHITE and BLACK shares (is the surface uniform?), the channel means and extremes
    /// (is it washed out, or clipped?), and an 8x6 luminance grid (does the picture have
    /// STRUCTURE?). The grid is the one that settles "white screen": a uniform grid means we
    /// presented a blank surface, and a varied one means we presented a picture and the
    /// screen is not showing it.
    fn describe(bytes: &[u8], bytes_per_row: u32, frame: u64, swizzle_bgra: bool) -> String {
        // See `note_vivid_frame` and the histogram below for what this frame contributes to the
        // run's flicker record, which is the reason this function does more than describe.
        const GRID_W: usize = 8;
        const GRID_H: usize = 6;
        let (mut white, mut black, mut total) = (0u64, 0u64, 0u64);
        let (mut sum_r, mut sum_g, mut sum_b) = (0u64, 0u64, 0u64);
        let (mut min_l, mut max_l) = (255u8, 0u8);
        let mut cells = [[0u64; GRID_W]; GRID_H];
        let mut cell_n = [[0u64; GRID_W]; GRID_H];
        // 32 levels a channel, satscan's quantisation. 32^3 u32 is 128 KB - too big for a
        // stack array on this target, so it is heap-allocated once per described frame, which
        // is a frame that has already had its whole surface copied off the GPU.
        let mut vivid_hist = vec![0u32; 32 * 32 * 32];
        for y in 0..HEIGHT as usize {
            let row = &bytes[y * bytes_per_row as usize..][..WIDTH as usize * 4];
            for x in 0..WIDTH as usize {
                let p = &row[x * 4..x * 4 + 4];
                // The surface format may be BGRA; the channel order only matters for the
                // per-channel means, never for luminance or the white/black shares.
                let (r, g, b) = if swizzle_bgra { (p[2], p[1], p[0]) } else { (p[0], p[1], p[2]) };
                total += 1;
                sum_r += r as u64;
                sum_g += g as u64;
                sum_b += b as u64;
                if r > 250 && g > 250 && b > 250 {
                    white += 1;
                }
                if r < 5 && g < 5 && b < 5 {
                    black += 1;
                }
                // >>> THE FLICKER DETECTOR, RUN ON THE DEVICE THAT HAS THE FLICKER.
                //
                // The user sees stray flat SATURATED shapes with hard polygon edges, on two
                // titles, only in the browser. An offline scan over captured shots finds them by
                // ranking on exactly this measure - and offline is the one place the
                // defect does not occur. Every attempt to sample it through the browser harness
                // failed for a mechanical reason: `page.locator().screenshot()` takes a large
                // fraction of a second and the harness refuses to overlap them, so a 3,600-frame
                // live window yielded SIX shots. No sampling schedule fixes that.
                //
                // So the measure moves in here, where the surface has already been read back for
                // this panel and costs nothing more: `mx >= 110 && mx - mn >= 90` is satscan's
                // own definition of "vivid" (bright, and far from grey), and the histogram below
                // is its quantisation to 32 levels a channel. A normal frame is mostly
                // desaturated and dark; a stray full-screen triangle is a wide run of one hue.
                // >>> STRICTLY SATURATED, because the loose threshold finds SCENE CUTS.
                //
                // satscan's offline threshold is `mx >= 110 && mx - mn >= 90`, which is right
                // for ranking whole frames but wrong for ranking CHANGES: a cut to a pale tan
                // loading screen puts `rgb(224,192,128)` - spread 96, just over the line -
                // across 57% of the frame in one frame, and it swamps everything. MEASURED on a
                // browser attract run: the three "biggest appearances" were all cuts, at
                // spreads of 96 and 160, and their where-maps filled nearly every cell.
                //
                // The defect is not a pale anything. The user's own frames are saturated
                // GREEN, CYAN and YELLOW - channels pinned at their extremes, spread near 200 -
                // so requiring 140 keeps every one of those and drops the tans. It cannot hide
                // a real shape: a stray flat triangle that is only slightly coloured is not
                // what any report of this defect describes.
                let (mx, mn) = (r.max(g).max(b), r.min(g).min(b));
                if mx >= 110 && mx - mn >= 140 {
                    vivid_hist
                        [((r as usize >> 5) << 10) | ((g as usize >> 5) << 5) | (b as usize >> 5)] += 1;
                }
                let l = ((r as u32 * 54 + g as u32 * 183 + b as u32 * 19) >> 8) as u8;
                min_l = min_l.min(l);
                max_l = max_l.max(l);
                let cy = y * GRID_H / HEIGHT as usize;
                let cx = x * GRID_W / WIDTH as usize;
                cells[cy][cx] += l as u64;
                cell_n[cy][cx] += 1;
            }
        }
        let pct = |n: u64| n as f64 * 100.0 / total.max(1) as f64;
        // The single most common vivid colour and how much of the frame it covers. ONE bucket,
        // not the vivid total: a stage of orange fire is a large vivid AREA spread over many
        // hues, while the defect is one flat colour, so the total cannot separate them and the
        // top bucket can. Measured on this title's own shots, an ordinary fire-lit fight frame
        // puts about 6% in its biggest bucket.
        // >>> THE MEASURE IS A COLOUR THAT SUDDENLY APPEARED, NOT THE FRAME'S BIGGEST ONE.
        //
        // The first version of this ranked frames by their DOMINANT vivid colour, and the user
        // named the flaw before it had produced anything: *"it won't be the dominant color
        // maybe"*. They are right, and a browser run confirmed it - the three "worst" frames of
        // a whole attract fight were 8.2% of `rgb(56,48,32)`, which is the stage's own dark
        // brown. A stray cyan shape covering a tenth of a frame is invisible to that measure on
        // any title whose art already has a big saturated area, which is every title here.
        //
        // A FLICKER is a colour that was not there a frame ago and is gone a frame later. So
        // this differences the histogram against the previous probed frame and takes the
        // largest INCREASE: a bucket going from nothing to a tenth of the screen in one frame is
        // the event, whatever else the frame contains and however much of it the shape covers.
        // The stage's brown contributes nothing, because it was there before.
        let (jump_i, jump_n) = {
            let mut prev = PREV_VIVID.lock().unwrap_or_else(|e| e.into_inner());
            let best = if prev.len() == vivid_hist.len() {
                vivid_hist
                    .iter()
                    .zip(prev.iter())
                    .enumerate()
                    .map(|(i, (now, was))| (i, now.saturating_sub(*was) as u64))
                    .max_by_key(|(_, d)| *d)
                    .unwrap_or((0, 0))
            } else {
                // The first probed frame has nothing to difference against. Reporting its whole
                // content as an "appearance" would put a guaranteed false positive at the top of
                // the list for every run.
                (0, 0)
            };
            *prev = vivid_hist.clone();
            best
        };
        let top_share = pct(jump_n);
        // >>> A BUCKET DECODES AT *32, NOT *8. `r >> 5` on a `u8` is THREE bits, so there are
        // eight levels a channel and each stands for a 32-wide band - satscan's own
        // quantisation, which prints `k * 32`. Decoding at *8 reported a bucket-7 channel as
        // 56, so a BRIGHT CYAN read out as a dark teal and a bright yellow as olive: the
        // detector was right and its report was describing a different colour. The index
        // packing (`<< 10` / `<< 5`) is wider than three bits and so collides with nothing;
        // only the human-readable decode was wrong.
        let top_rgb = (((jump_i >> 10) & 7) * 32, ((jump_i >> 5) & 7) * 32, (jump_i & 7) * 32);
        // WHERE it appeared, as an 8x6 map of the frame. A stray triangle is a run of adjacent
        // cells; a bloom or a fade is spread over all of them, and a cut changes every cell.
        // Without this the report names a colour and a frame and cannot say which of those it
        // is, and re-running to a present number in a browser is not reproducible.
        let mut where_map = [[0u8; GRID_W]; GRID_H];
        for y in 0..HEIGHT as usize {
            let row = &bytes[y * bytes_per_row as usize..][..WIDTH as usize * 4];
            for x in 0..WIDTH as usize {
                let p = &row[x * 4..x * 4 + 4];
                let (r, g, b) = if swizzle_bgra { (p[2], p[1], p[0]) } else { (p[0], p[1], p[2]) };
                let i = ((r as usize >> 5) << 10) | ((g as usize >> 5) << 5) | (b as usize >> 5);
                if i == jump_i && jump_n > 0 {
                    let (cy, cx) = (y * GRID_H / HEIGHT as usize, x * GRID_W / WIDTH as usize);
                    where_map[cy][cx] = where_map[cy][cx].saturating_add(1);
                }
            }
        }
        note_vivid_frame(frame, top_share, top_rgb, where_map);
        let mut out = format!(
            "presented frame {frame}: {:.1}% pure white, {:.1}% pure black, \
             mean rgb ({:.0},{:.0},{:.0}), luminance {min_l}..{max_l}\n",
            pct(white),
            pct(black),
            sum_r as f64 / total.max(1) as f64,
            sum_g as f64 / total.max(1) as f64,
            sum_b as f64 / total.max(1) as f64,
        );
        // A uniform surface and a picture are told apart by this and nothing else above it.
        out.push_str(if max_l - min_l < 8 {
            "the surface is UNIFORM - we presented a blank picture, so the fault is UPSTREAM \
             of the canvas\n"
        } else {
            "the surface HAS STRUCTURE - we presented a picture, so a blank SCREEN is a \
             compositing fault, not a render one\n"
        });
        for row in cells.iter().zip(cell_n.iter()) {
            out.push(' ');
            for (sum, n) in row.0.iter().zip(row.1.iter()) {
                let mean = (sum / (*n).max(1)) as u8;
                // A coarse ramp: the SHAPE is the reading, not the exact level.
                out.push(match mean {
                    0..=31 => '.',
                    32..=63 => ':',
                    64..=95 => '-',
                    96..=127 => '=',
                    128..=159 => '+',
                    160..=191 => '*',
                    192..=223 => '#',
                    _ => '@',
                });
                out.push(' ');
            }
            out.push('\n');
        }
        out
    }
}

/// Where a presented frame's render time went. See [`LivePlayback::present`].
#[derive(Default)]
struct RenderSplit {
    build_ms: f64,
    /// The part of `build_ms` spent awaiting async pipeline creation - see
    /// `LivePlayback::warm_pipelines`. The browser's compile, not our scene build.
    pipe_wait_ms: f64,
    encode_ms: f64,
    /// `encode_ms` broken down by `encode_chain`'s own phases, summed over the frame.
    prepare_ms: f64,
    upload_ms: f64,
    /// `upload_ms` split into its two halves - see `EncodePhases::arena_ms`. The combined
    /// number named no fix: a course-load frame read 2,642 ms of "upload" while uploading zero
    /// textures and zero bytes.
    arena_ms: f64,
    arena_create_ms: f64,
    arena_write_ms: f64,
    ubo_bg_ms: f64,
    /// The parts of `encode_chain` that are not a pass - see `gpu::EncodePhases`. Summed over
    /// the window like every other phase here.
    precompile_ms: f64,
    retire_ms: f64,
    resident_ms: f64,
    pass_ms: f64,
    /// The four wall times that CLOSE the encode instead of adding another name to it - see
    /// `EncodePhases::chain_head_ms`. `CHAIN`, above, is a residual with no internal structure;
    /// these say which of head / per-scene setup / in-pass-but-unnamed / tail it is, and on this
    /// engine that residual is most of the encode.
    chain_head_ms: f64,
    scene_loop_ms: f64,
    pass_wall_ms: f64,
    chain_tail_ms: f64,
    negw_ms: f64,
    clip_measures: u64,
    head_sweep_ms: f64,
    head_scan_ms: f64,
    head_rtt_ms: f64,
    gxp_draws: u64,
    fixed_draws: u64,
    submit_ms: f64,
    /// `submit_ms` broken into its five parts - see the write site in `present`. `capture` is
    /// the probe/write-back copies encoded after the chain, `finish` is `encoder.finish()`,
    /// `submit` is `queue.submit`, `maps` is the map/poll/backpressure bookkeeping and
    /// `present` is `queue.present`. They have different fixes, so a combined number named
    /// none of them.
    sub_capture_ms: f64,
    sub_finish_ms: f64,
    sub_submit_ms: f64,
    sub_maps_ms: f64,
    sub_present_ms: f64,
    scenes: u64,
    draws: u64,
    presents: u64,
    /// The WORST single present of the window, and what it did.
    ///
    /// A window mean cannot answer this title's question. Its frames range from 276 to 714
    /// draws depending on what is on screen, so a window averaging 509 draws can be mostly
    /// cheap frames plus two catastrophic ones - and the mean then reports a per-draw cost
    /// that no frame in the window actually paid. The worst frame is the one to explain.
    worst_build_ms: f64,
    worst_pipe_wait_ms: f64,
    worst_draws: usize,
    worst_work: vitaslop_runtime::render::BuildWork,
    /// The same, for the worst present by ENCODE - which is not always the same frame as the
    /// worst by build, and encode is the larger half now.
    worst_encode_ms: f64,
    worst_encode_draws: usize,
    worst_enc_work: vitaslop_platform::gpu::EncodeWork,
    /// The worst encode frame's OWN prepare/upload/pass split.
    ///
    /// # Why the counters were not enough
    /// A device capture produced a worst encode frame of 32.5 ms against a 10.8 ms window
    /// mean, at 474 draws against 473 - and with every counter in `worst_enc_work` identical
    /// to the mean's, down to the buffer count and the bytes written. Identical work, three
    /// times the time. The counters say what was DONE and cannot say where the time went, and
    /// the phase split was reported for the window mean only, so the one frame that needed
    /// explaining was the one frame with no breakdown. `prepare` and `upload` have completely
    /// different causes (bind-group construction against buffer writes and allocation), so
    /// without this the outlier cannot even be attributed to a half.
    worst_enc_phases: vitaslop_platform::gpu::EncodePhases,
    /// The window's build work, summed here rather than read globally, so it covers exactly
    /// the presents this window counted.
    work: vitaslop_runtime::render::BuildWork,
    /// What `encode_chain` DID over this window - see `vitaslop_platform::gpu::EncodeWork`.
    enc_work: vitaslop_platform::gpu::EncodeWork,
    /// >>> WHERE `prepare` WENT, ON THE ENGINE THAT PAYS FOR IT.
    ///
    /// `VITASLOP_PREPARE_SPLIT` has always fed these counters on both engines, and only the
    /// DESKTOP ever printed them - so the browser reported `encode 4.7 ms (prepare 3.6 ...)`
    /// and nothing inside a phase whose candidates want opposite fixes (hashing a vertex
    /// stream to key a cache, copying into a pass arena, building a bind group). The desktop's
    /// answer does not transfer: after resident geometry its `prepare` is 0.6 ms while the
    /// browser's is several, which is precisely a browser-only cost that the one engine
    /// printing the split cannot see. Same defect class as the phase timers before
    /// `perf::set_clock` existed.
    ///
    /// Empty and free unless the knob is on - the counters are clock reads on a path that
    /// makes no WebGPU call, which is why they are the one instrument here that is asked for.
    prep: vitaslop_platform::gpu::PrepareSplit,
}

/// Supersample factor for the live browser render (`VITASLOP_BROWSER_SUPERSAMPLE`).
///
/// Defaults to 1 - the panel's own resolution, which is what the guest asks the display
/// buffer to be rasterised at. The antialiasing a title really requests is on the render
/// targets it creates multisampled, and that is honoured now, so there is nothing left for
/// this to do but differ from the desktop. It used to default to 2 while the live page
/// always overrode it to 1, which meant no engine ever ran the documented default and a
/// phone could not be compared with a review shot at all.
///
/// A value that is not a positive integer is an ERROR rather than a silent fallback to the
/// default - a run configured by a typo would otherwise publish a rate for a resolution
/// nobody asked for.
fn supersample() -> u32 {
    match vitaslop_runtime::knobs::var("VITASLOP_BROWSER_SUPERSAMPLE") {
        Err(_) => 1,
        Ok(v) => v
            .parse::<u32>()
            .ok()
            .filter(|n| *n >= 1)
            .unwrap_or_else(|| panic!("VITASLOP_BROWSER_SUPERSAMPLE={v} is not a positive integer")),
    }
}

/// Whether the live loop leaves the wall floor's clock gain out of a frame's charge - see the
/// charge in `run_live`. `VITASLOP_PACE_FLOOR_FREE=0` is the arm back.
fn pace_floor_free() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| vitaslop_runtime::knobs::var("VITASLOP_PACE_FLOOR_FREE").as_deref().map(str::trim) != Ok("0"))
}

/// Whether the pacing loop refunds the one-period floor it charged short frames out of later
/// long ones - see the charge in `run_live`. `VITASLOP_PACE_REFUND=0` is the arm back.
fn pace_refund() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| vitaslop_runtime::knobs::var("VITASLOP_PACE_REFUND").as_deref().map(str::trim) != Ok("0"))
}

/// `VITASLOP_EARLY_WAIT_ANY=1`: an early completion waits for EVERY in-flight readback of its
/// targets before submitting (the old rule) instead of only for a full slot ring.
fn early_wait_any() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| vitaslop_runtime::knobs::flag("VITASLOP_EARLY_WAIT_ANY"))
}

/// >>> SERVE A PARKED GPU WAIT BEFORE THE PRESENT, NOT AFTER IT.
///
/// The run worker served early completions (a guest parked in `sceGxmFinish` or a notification
/// wait on a small target) only between its own spans, and the present is one synchronous span
/// of 27-37 ms on the phone. MEASURED (031, a baseball title's pitches): the render thread parked right as the
/// present began, or while the flip's resolve was still being applied, and waited the whole
/// present before its batch was even started - ~70 ms a frame blocked. Served here, the batch
/// renders first and the guest resumes while the present encodes. The batch's scenes (the NEXT
/// frame's small targets) then reach the GPU before this frame's composite, which can sample
/// the same target textures - nothing the guest can observe, at most one frame of a probe on
/// screen. `VITASLOP_EARLY_GRACE_MS=<ms>` also waits that long for one to arrive; `-1` is the
/// arm back (served after the present, as before). Default 0: serve what is queued, no wait.
fn early_grace_ms() -> Option<f64> {
    static V: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let g = vitaslop_runtime::knobs::var("VITASLOP_EARLY_GRACE_MS").ok().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(0.0);
        (g >= 0.0).then_some(g)
    })
}

/// >>> RENDER-TARGET WRITE-BACKS GO INTO GUEST MEMORY AT THE FLIP, NOT AFTER THE PRESENT.
///
/// Under SMP each write-back batch stops every guest worker (`X` waiting for them, `Y` the
/// writes). Taken after the present it lands in the middle of the render thread's frame -
/// MEASURED on the phone (110, a baseball at-bat): 27 of 30 frames, 1.3 ms/f, inside the ~30 ms the
/// render thread needs from its vblank to its flip against a 33.3 ms budget. At the flip the
/// render thread is about to park for the next vblank anyway and the main thread is polling,
/// so the same pause costs the critical path nothing. The pixels are no older for it: they are
/// written before the thread that reads them resumes, and any copy that landed in between is
/// written too. `VITASLOP_WRITEBACK_AT_FLIP=0` is the arm back (apply after the present).
fn writeback_at_flip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| vitaslop_runtime::knobs::var("VITASLOP_WRITEBACK_AT_FLIP").as_deref().map(str::trim) != Ok("0"))
}

/// `VITASLOP_CARRY_UNPRESENTED=0`: the arm back - drop an unpresented frame's scenes whole.
fn carry_unpresented_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| vitaslop_runtime::knobs::var("VITASLOP_CARRY_UNPRESENTED").as_deref().map(str::trim) != Ok("0"))
}

/// A scene's render target, as the key a later frame's render of the same target supersedes.
fn scene_target_key(s: &vitaslop_runtime::capture::Scene) -> Option<(u32, u32, u32)> {
    match (&s.color, &s.depth) {
        (Some(c), _) => Some((c.data_addr, c.width, c.height)),
        (None, Some(d)) => Some((d.depth_addr, 0, 0)),
        (None, None) => None,
    }
}

/// >>> A FRAME THAT IS NEVER PRESENTED STILL RENDERED ITS OFFSCREEN TARGETS, AND A TITLE MAY
/// >>> RENDER ONE OF THEM ONLY ONCE.
///
/// The live loop presents only the newest guest frame of a tick (a slow device runs two or
/// more per present; a fast-forward presents none), and every earlier frame's scenes were
/// DROPPED whole. A target the title paints every frame loses nothing by that. A target it
/// paints ONCE - a bake at a screen transition, then sampled for the rest of the scene - is
/// lost for good, and the renderer then samples a target nobody rendered.
///
/// MEASURED on the phone (a baseball at-bat): the 256x256 map the players' light cells are gathered
/// from is rendered twice at load and never again; the phone's copy read rows
/// [113,112,85,81,87,103,102,112] against the desktop's [51,56,59,61,59,67,57,52], its 8x8
/// ambient cubes came out ~2x bright and warm (235,183,155 vs 122,112,114), and every lit
/// surface followed: grey road uniforms khaki, grey buildings salmon.
///
/// So an unpresented frame's offscreen scenes are CARRIED to the next present - each target's
/// latest frame's scenes only, a target a newer frame renders again drops out (`supersede_carried`), and a
/// display buffer is never carried (the newest frame's display is what is shown). Bounded by
/// the number of distinct targets, not by frames. `VITASLOP_CARRY_UNPRESENTED=0` is the arm back.
fn carry_unpresented(
    carried: &mut Vec<vitaslop_runtime::capture::Scene>,
    old: Vec<vitaslop_runtime::capture::Scene>,
    display: &std::collections::HashSet<u32>,
) {
    if !carry_unpresented_on() {
        return;
    }
    let keep: Vec<vitaslop_runtime::capture::Scene> = old
        .into_iter()
        .filter(|s| !s.completed_early && !s.color.as_ref().is_some_and(|c| display.contains(&c.data_addr)))
        .filter(|s| scene_target_key(s).is_some())
        .collect();
    // A target this frame rendered replaces what an EARLIER frame left for it - all of it, since
    // one frame may build a target in several scenes (and every one of those is kept).
    supersede_carried(carried, &keep);
    carried.extend(keep);
}

/// Drop every carried scene whose target `newer` renders again - the newer render supersedes it.
fn supersede_carried(carried: &mut Vec<vitaslop_runtime::capture::Scene>, newer: &[vitaslop_runtime::capture::Scene]) {
    if carried.is_empty() {
        return;
    }
    let keys: std::collections::HashSet<(u32, u32, u32)> = newer.iter().filter_map(scene_target_key).collect();
    carried.retain(|c| scene_target_key(c).is_none_or(|k| !keys.contains(&k)));
}

/// TEMPORARY TELEMETRY (`VITASLOP_MEM_FIND=<frame>:<hex bytes>[,<hex bytes>...]`): at the first
/// guest frame at or after `<frame>`, scan the whole guest memory for each byte pattern and name
/// up to 24 addresses holding it, with the 16 bytes around each. For "the guest took this value
/// from memory - where" when the value is not in any render target (a baseball title's load-bake ClearColor).
fn mem_find_at(sched: &browser_sched::BrowserSched, frame: u64) {
    static SPEC: std::sync::OnceLock<Option<(u64, Vec<Vec<u8>>)>> = std::sync::OnceLock::new();
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let Some((at, pats)) = SPEC
        .get_or_init(|| {
            let v = vitaslop_runtime::knobs::var("VITASLOP_MEM_FIND").ok()?;
            let (f, rest) = v.split_once(':')?;
            let pats: Vec<Vec<u8>> = rest
                .split(',')
                .filter_map(|h| {
                    let h = h.trim();
                    (h.len() % 2 == 0 && !h.is_empty())
                        .then(|| (0..h.len()).step_by(2).filter_map(|i| u8::from_str_radix(&h[i..i + 2], 16).ok()).collect())
                })
                .collect();
            Some((f.trim().parse().ok()?, pats))
        })
        .as_ref()
    else {
        return;
    };
    if frame < *at || DONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let (base, size) = {
        let h = sched.host.lock().unwrap();
        (h.state.base, h.state.mem_bytes)
    };
    const CHUNK: u32 = 1 << 20;
    let mut buf = vec![0u8; CHUNK as usize + 64];
    for pat in pats {
        let mut hits: Vec<String> = Vec::new();
        let mut total = 0usize;
        let mut off = 0u32;
        while off < size {
            let len = (CHUNK + 64).min(size - off);
            let b = &mut buf[..len as usize];
            if sched.read_guest(base.wrapping_add(off), b) {
                let limit = (CHUNK as usize).min(b.len());
                let mut i = 0;
                while i + pat.len() <= b.len() && i < limit {
                    if b[i..i + pat.len()] == pat[..] {
                        total += 1;
                        if hits.len() < 24 {
                            let lo = i.saturating_sub(8) & !3;
                            let ctx: String = b[lo..(lo + 24).min(b.len())].iter().map(|x| format!("{x:02x}")).collect();
                            hits.push(format!("{:#010x} [{:#010x}: {ctx}]", base.wrapping_add(off) as usize + i, base.wrapping_add(off) as usize + lo));
                        }
                    }
                    i += 1;
                }
            }
            off = off.saturating_add(CHUNK);
        }
        let hex: String = pat.iter().map(|x| format!("{x:02x}")).collect();
        web_sys::console::log_1(&JsValue::from_str(&format!(
            "rtt probe: MEMFIND f{frame} {hex}: {total} hit(s) {}",
            hits.join(" ")
        )));
    }
}

/// Frame to fast-forward the live loop to (`VITASLOP_BROWSER_FASTFORWARD`), unpaced.
///
/// # Why an emulator that is keeping up still needs this
/// The live loop advances the guest at 60 Hz of WALL-CLOCK time, which is the right
/// behaviour for playing - but it also means that reaching a screen tens of thousands of
/// frames into a title costs that many sixtieths of a second no matter how much headroom
/// the machine has. One retail racer's race is ~44,700 flips: twelve and a half minutes
/// at best, before any per-frame cost. Below this frame the loop runs as fast as the
/// machine allows and presents only the newest frame; at and above it the loop paces
/// normally, so the fps the meter publishes is a real-time rate and not a fast-forward
/// artefact. Zero (the default) means never fast-forward.
fn fastforward_to() -> u64 {
    match vitaslop_runtime::knobs::var("VITASLOP_BROWSER_FASTFORWARD") {
        Err(_) => 0,
        Ok(v) => v
            .parse::<u64>()
            .unwrap_or_else(|_| panic!("VITASLOP_BROWSER_FASTFORWARD={v} is not a frame number")),
    }
}

/// Frame from which a FAST-FORWARD still RENDERS (`VITASLOP_BROWSER_RENDER_FROM`), even though
/// it is still unpaced and nobody is watching. The browser's half of
/// `VITASLOP_HEADLESS_RENDER_FROM`; see the use site for the measurement that asked for it.
///
/// Default (`ff_to`, i.e. unset) is the old behaviour: render nothing below the target. `0`
/// renders every frame of the fast-forward, which is a faithful dense sequence at one full
/// replay's render cost - the arm for "is this defect the title's or my rig's".
fn fastforward_render_from(ff_to: u64) -> u64 {
    match vitaslop_runtime::knobs::var("VITASLOP_BROWSER_RENDER_FROM") {
        Err(_) => ff_to,
        Ok(v) => v
            .parse::<u64>()
            .unwrap_or_else(|_| panic!("VITASLOP_BROWSER_RENDER_FROM={v} is not a frame number"))
            .min(ff_to),
    }
}

/// Whether a run may proceed on a software rasteriser (`VITASLOP_ALLOW_SOFTWARE_GPU`).
///
/// OFF by default, and the default is the point. SwiftShader renders a plausible picture
/// at roughly a thirtieth of the speed, so a software run publishes a frame rate that
/// describes the rasteriser while looking exactly like a browser result. It stays
/// available for a machine with no GPU at all, where seeing the frame is still worth
/// something - but a run that does not ask for it now refuses rather than quietly
/// producing a number nobody can use.
fn allow_software_gpu() -> bool {
    vitaslop_runtime::knobs::flag("VITASLOP_ALLOW_SOFTWARE_GPU")
}

/// Whether the per-window performance report is also written to the browser CONSOLE
/// (`VITASLOP_PERF_CONSOLE`).
///
/// OFF by default. The report is eight multi-line sections per window; on the page a
/// person actually plays on, that is a firehose that buries anything they might need to
/// see, and this page is the product rather than the instrument. Nothing is lost by
/// default: every section still reaches the on-screen diagnostics panel and the
/// dev-server sink, which is where a measurement is read from anyway.
fn perf_console() -> bool {
    vitaslop_runtime::knobs::flag("VITASLOP_PERF_CONSOLE")
}

/// What the browser's WebGPU adapter actually IS, and whether it is a real GPU.
///
/// # Why this is not optional decoration
/// An fps without the backend that produced it is not a measurement. Every browser run
/// of this project so far launched Chrome with `--enable-unsafe-swiftshader`, and a
/// headless Chrome has no GPU - so every frame was CPU-rasterised and every published
/// rate described SwiftShader, not a browser anyone uses. Nothing in the run said so.
/// This type is how a run says so, and by default how it REFUSES: the house rule is that
/// a fallback reports itself, and a software rasteriser is the largest fallback in the
/// system.
/// >>> WHETHER THE ADAPTER SAYS THIS IS A PHONE, WHICH `navigator.deviceMemory` CANNOT.
///
/// `deviceMemory` is capped at 8 by its own specification, so the target phone reports the same
/// 8 GB a workstation does and every memory budget scales by 1.00 on the one device the scaling
/// was written for. The GPU vendor is not capped and is not a guess: `img-tec` is PowerVR, and
/// nothing but a mobile part ships one.
///
/// # AND IT IS DELIBERATELY NOT WIRED TO THE BUDGETS. Read this before doing that.
/// `knobs::scale_budget` only ever makes a budget SMALLER, and the texture budget is what gates
/// `transcoded_source`'s refusal to re-encode the guest's BC textures to ETC2 - a SECOND lossy
/// step over the title's own compression. Tightening the budget here would therefore buy memory
/// by spending picture quality, silently, on the exact device the change was aimed at
/// [[vitaslop-never-trade-quality]]. And the measurement does not ask for it: the phone dump
/// that raised this reports a 98 MB texture working set against a 477 MB budget and a 308 MB
/// wasm heap, with 12.7 ms of SLEEP in every 33.5 ms frame. Nothing there is short of memory.
///
/// So this reports, and changes nothing. If a device ever does show real memory pressure, the
/// budget to move is one that does not gate an encoder.
static ADAPTER_LOOKS_MOBILE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// GPU vendor strings that only ship in a phone or tablet. Matched against the WebGPU adapter's
/// own `vendor`/`architecture`, lowercased.
const MOBILE_ADAPTER_MARKERS: &[&str] =
    &["img-tec", "imagination", "powervr", "adreno", "qualcomm", "mali", "arm", "apple"];

struct AdapterProbe {
    /// A one-line description for the page and the harness.
    summary: String,
    /// True when the adapter is a CPU rasteriser rather than a GPU.
    software: bool,
    /// True when this is a WebGPU COMPATIBILITY-MODE adapter - see
    /// [`vitaslop_platform::gpu::set_compat_mode`], whose whole rule set this decides.
    ///
    /// >>> THIS IS READ HERE BECAUSE NOTHING WAS READING IT ANYWHERE.
    /// `gpu::compat_mode()` gates four sRGB-twin declarations, and the note beside it records a
    /// device measurement - Chrome blocklisted the Imagination driver and left only the
    /// compatibility adapter, on which a texture carrying a view of another format fails to
    /// create, taking 5 targets, 4,776 bind groups and 1,173 render passes down with it and
    /// producing a BLACK FRAME. The gate was written; `set_compat_mode` was never called from
    /// anywhere in the tree, so the flag was permanently false and the whole provision was dead
    /// code. A switch nobody throws is not a safeguard, it is a comment.
    compat: bool,
}

/// Names a software WebGPU implementation goes by, lowercased. Chrome reports SwiftShader
/// through `architecture`; the others turn up on Linux/CI Vulkan stacks and on D3D WARP.
const SOFTWARE_ADAPTER_MARKERS: &[&str] =
    &["swiftshader", "llvmpipe", "lavapipe", "softpipe", "warp", "basic render", "microsoft basic"];

/// `setTimeout` as an await point.
async fn sleep_ms(ms: i32) {
    let p = js_sys::Promise::new(&mut |resolve, _reject| {
        let global = js_sys::global();
        if let Ok(f) = js_sys::Reflect::get(&global, &JsValue::from_str("setTimeout"))
            && let Ok(f) = f.dyn_into::<js_sys::Function>() {
                let _ = f.call2(&global, &resolve, &JsValue::from_f64(ms as f64));
            }
    });
    let _ = wasm_bindgen_futures::JsFuture::from(p).await;
}

async fn probe_webgpu_adapter() -> Option<AdapterProbe> {
    use js_sys::{Function, Object, Reflect};
    let global = js_sys::global();
    // `navigator` is `Navigator` on the page and `WorkerNavigator` in a worker; both
    // carry `gpu`, so reflection covers the two homes with one path.
    let navigator = Reflect::get(&global, &JsValue::from_str("navigator")).ok()?;
    let gpu = Reflect::get(&navigator, &JsValue::from_str("gpu")).ok()?;
    let request: Function = Reflect::get(&gpu, &JsValue::from_str("requestAdapter"))
        .ok()?
        .dyn_into()
        .ok()?;
    let options = Object::new();
    Reflect::set(
        &options,
        &JsValue::from_str("powerPreference"),
        &JsValue::from_str("high-performance"),
    )
    .ok()?;
    let promise: js_sys::Promise = request.call1(&gpu, &options).ok()?.dyn_into().ok()?;
    let adapter = wasm_bindgen_futures::JsFuture::from(promise).await.ok()?;
    if adapter.is_null() || adapter.is_undefined() {
        return None;
    }
    let info = Reflect::get(&adapter, &JsValue::from_str("info")).ok()?;
    let field = |key: &str| {
        Reflect::get(&info, &JsValue::from_str(key))
            .ok()
            .and_then(|v| v.as_string())
            .filter(|s| !s.is_empty())
    };
    let vendor = field("vendor").unwrap_or_else(|| "?".into());
    let architecture = field("architecture").unwrap_or_else(|| "?".into());
    let device = field("device").unwrap_or_else(|| "?".into());
    let description = field("description").unwrap_or_else(|| "?".into());
    // A fallback adapter is software by definition, whatever it calls itself.
    let is_fallback = Reflect::get(&info, &JsValue::from_str("isFallbackAdapter"))
        .ok()
        .and_then(|v| v.as_bool())
        .or_else(|| {
            Reflect::get(&adapter, &JsValue::from_str("isFallbackAdapter"))
                .ok()
                .and_then(|v| v.as_bool())
        })
        .unwrap_or(false);
    let haystack = format!("{vendor} {architecture} {device} {description}").to_lowercase();
    let software =
        is_fallback || SOFTWARE_ADAPTER_MARKERS.iter().any(|m| haystack.contains(m));
    // Matched on the two fields a driver actually fills in, not on `description`, which on some
    // desktop parts carries a marketing string containing an unrelated vendor name. See
    // `ADAPTER_LOOKS_MOBILE` - this is READ ONLY BY THE PANEL and moves no budget.
    let mobile_haystack = format!("{vendor} {architecture}").to_lowercase();
    ADAPTER_LOOKS_MOBILE.store(
        !software && MOBILE_ADAPTER_MARKERS.iter().any(|m| mobile_haystack.contains(m)),
        std::sync::atomic::Ordering::Relaxed,
    );
    // `featureLevel` is the adapter's own word for which validation regime it is under
    // ("core" or "compatibility"). Read through reflection like every other field here, so a
    // browser that does not expose it yet returns `None` and is treated as core - which is what
    // it was before this existed.
    let feature_level = Reflect::get(&adapter, &JsValue::from_str("featureLevel"))
        .ok()
        .and_then(|v| v.as_string())
        .or_else(|| {
            Reflect::get(&info, &JsValue::from_str("featureLevel")).ok().and_then(|v| v.as_string())
        });
    let compat = feature_level.as_deref() == Some("compatibility");
    Some(AdapterProbe {
        summary: format!(
            "vendor={vendor} arch={architecture} device={device} desc={description} featureLevel={}{}{}",
            feature_level.as_deref().unwrap_or("(not reported)"),
            if compat { " COMPATIBILITY-MODE" } else { "" },
            if is_fallback { " FALLBACK" } else { "" }
        ),
        software,
        compat,
    })
}

impl LivePlayback {
    /// Collect a landed GPU timestamp readback. `VITASLOP_TS_DELAY_MS=<ms>` (a TEST RIG) holds
    /// a landed one until it has been in flight that long: the phone's map callbacks arrive ~1 s
    /// late (its RTT copies, the same mechanism, averaged 912 ms) while its work-done callbacks
    /// take 34 ms, and a desktop cannot otherwise show what the GPU budget does with that.
    fn poll_timestamps(&mut self) {
        let delay = ts_delay_ms();
        if delay > 0.0
            && let Some(t) = now_ms()
        {
            if self.gxm.ts_pending() && self.ts_pending_at == 0.0 {
                self.ts_pending_at = t;
            }
            if self.ts_pending_at != 0.0 && t - self.ts_pending_at < delay {
                return;
            }
        }
        self.gxm.ts_poll();
    }

    /// Acquire WebGPU on `target` (a canvas on the main thread, or an OffscreenCanvas
    /// in a worker) and build the general pipeline. `report` sinks the FPS meter.
    async fn new(
        target: wgpu::SurfaceTarget<'static>,
        offscreen: Option<web_sys::OffscreenCanvas>,
        report: Report,
    ) -> Result<LivePlayback, JsValue> {
        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(target)
            .map_err(|e| JsValue::from_str(&format!("create_surface: {e}")))?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
                apply_limit_buckets: false,
            })
            .await
            .map_err(|_| JsValue::from_str("no WebGPU adapter (browser support required)"))?;

        // Say what we got, before anything renders through it, and refuse a CPU
        // rasteriser unless the run explicitly asked for one. An fps measured on
        // SwiftShader describes SwiftShader; publishing it as a browser number is the
        // mistake this check exists to make impossible.
        // >>> `adapter.get_info()` IS NOT CALLED HERE, and that is deliberate.
        //
        // On the WebGPU backend it compiles to a bare `adapter.info` property read in the
        // generated glue, with no guard. When that object is null the read throws a JS
        // `TypeError` that no Rust `Result` can catch, and because this runs in the emulator's
        // WORKER it takes the whole worker down - the user sees
        // `worker error: Uncaught TypeError: Cannot read properties of null (reading 'info')`
        // and nothing else. That was REPORTED from a device and never reproduced on this
        // machine, which is exactly the shape of failure worth removing rather than explaining.
        //
        // Nothing is lost. `info.name` is EMPTY on every browser measured here (the device's own
        // capture reads `wgpu name unavailable`), and the software check is what
        // `probe_webgpu_adapter` already answers, more precisely: it reads vendor, architecture
        // and `isFallbackAdapter` off `GPUAdapterInfo` through reflection, every step of which
        // returns `None` instead of throwing. `device_type == Cpu` only ever caught a FALLBACK
        // adapter, which that probe catches by name.
        let probe = probe_webgpu_adapter().await;
        let software = probe.as_ref().is_some_and(|p| p.software);
        // >>> AND TELL THE RENDERER, BEFORE IT CREATES ITS FIRST TEXTURE. See `AdapterProbe`'s
        // `compat` field: every sRGB twin in the renderer is gated on this and nothing was ever
        // setting it.
        if probe.as_ref().is_some_and(|p| p.compat) {
            vitaslop_platform::gpu::set_compat_mode(true);
            logging::note(
                "adapter: this is a WebGPU COMPATIBILITY-MODE adapter, so no render target                  declares an sRGB twin view - such a texture cannot be created at all under                  compat validation, and one that fails takes every view, bind group, pass and                  submit built on it down with it.",
            );
        }
        let summary = format!(
            "adapter: {} | {}{}",
            probe.as_ref().map(|p| p.summary.as_str()).unwrap_or("navigator.gpu unreadable"),
            "wgpu name unavailable",
            if software { " | SOFTWARE RASTERISER" } else { " | GPU" },
        );
        logging::note(&summary);
        report.emit("adapter", &summary);
        // >>> WHICH COMPRESSED TEXTURE FAMILIES THIS ADAPTER OFFERS, because it decides the
        // single biggest memory question this renderer has and cannot be guessed from here.
        //
        // A guest PVRTC or UBC surface has no WebGPU format on every device we have looked at,
        // so it is CPU-decoded to RGBA8 - an 8x expansion. MEASURED on a race frame: 121 PVRTC
        // textures occupying 110 MB that are ~14 MB in their native 4bpp form, inside a 260 MB
        // working set against a 256 MB budget. On a phone the allocation past that budget is
        // what fails, and a failed texture draws WHITE.
        //
        // The fix depends entirely on what the DEVICE supports, and the two answers are
        // different pieces of work: `texture-compression-bc` means the guest's UBC1/2/3 blocks
        // can be handed over verbatim with no transcode at all, while ASTC or ETC2 alone means
        // a real transcoder. Printing the set turns that from an argument into a lookup, and it
        // costs one line per run. [[vitaslop-browser-gpu-must-be-proven]]
        let f = adapter.features();
        let compressed: Vec<&str> = [
            (wgpu::Features::TEXTURE_COMPRESSION_BC, "bc"),
            (wgpu::Features::TEXTURE_COMPRESSION_ETC2, "etc2"),
            (wgpu::Features::TEXTURE_COMPRESSION_ASTC, "astc"),
        ]
        .iter()
        .filter(|(bit, _)| f.contains(*bit))
        .map(|(_, name)| *name)
        .collect();
        let compressed = format!(
            "adapter compressed-texture support: {}",
            if compressed.is_empty() {
                "NONE - every PVRTC/UBC surface is decoded to RGBA8, ~8x expanded".to_string()
            } else {
                compressed.join(", ")
            }
        );
        logging::note(&compressed);
        // >>> ITS OWN ID. `Report::emit` RATE-LIMITS BY ID (100 ms), and this fires immediately
        // after the `adapter` summary above - so publishing it under the same name meant it was
        // DROPPED on every run this line has ever existed for. The one fact that decides whether
        // any compressed-texture work reaches a device has never been visible on a device.
        report.emit("adapter-compression", &compressed);
        // >>> AND THE OTHER FEATURES THAT DECIDE WHAT THIS RENDERER DOES, by name, because a
        // phone dump cannot otherwise say which of two renderers it is describing.
        //
        // `depth-clip-control` is the one that motivated this. A baseball title's post-hit "wedge" was
        // diagnosed and fixed on the DESKTOP as a near-plane clamp (`unclipped_depth`), and the
        // next phone dump still showed a wedge. Those two facts only compose into a diagnosis if
        // it is known whether the phone's adapter offers the feature at all: with it absent the
        // device ALWAYS clipped, the desktop fix could never have been its bug, and the wedge on
        // the phone is a different draw wanting a different investigation. Without this line
        // that question costs a round trip to a sleeping user.
        //
        // `timestamp-query` decides whether GPU TIME is a measurement or an apology, and the
        // panel's own text already depends on which.
        let features = [
            (wgpu::Features::DEPTH_CLIP_CONTROL, "depth-clip-control"),
            (wgpu::Features::TIMESTAMP_QUERY, "timestamp-query"),
            (wgpu::Features::DUAL_SOURCE_BLENDING, "dual-source-blending"),
            (wgpu::Features::FLOAT32_FILTERABLE, "float32-filterable"),
            (wgpu::Features::SHADER_F16, "shader-f16"),
        ];
        let have: Vec<&str> =
            features.iter().filter(|(b, _)| f.contains(*b)).map(|(_, n)| *n).collect();
        let missing: Vec<&str> =
            features.iter().filter(|(b, _)| !f.contains(*b)).map(|(_, n)| *n).collect();
        let feature_line = format!(
            "adapter features OFFERED: {} | NOT offered: {} >>> `depth-clip-control` ABSENT means \
             this device clips at the near AND far planes whatever the renderer asks for, so no \
             near-plane diagnosis taken on a desktop that HAS it transfers here.",
            if have.is_empty() { "none of the ones that matter".to_string() } else { have.join(", ") },
            if missing.is_empty() { "none".to_string() } else { missing.join(", ") },
        );
        logging::note(&feature_line);
        report.emit("adapter-features", &feature_line);
        if software && !allow_software_gpu() {
            return Err(JsValue::from_str(&format!(
                "{summary}\nRefusing to run: this is a CPU rasteriser, not a GPU. A frame rate \
                 measured here describes the software rasteriser and says nothing about the \
                 browser. Give the page a real GPU (a headed window, or headless Chrome with a \
                 GPU), or set VITASLOP_ALLOW_SOFTWARE_GPU=1 to accept a software run."
            )));
        }

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vitaslop-web-gxm"),
                required_features: vitaslop_platform::gpu::wanted_features(&adapter),
                // Raise the resolution-derived limits to the adapter's: a real title
                // binds textures past the conservative downlevel floor (some titles
                // have a ~2480px atlas). WebGPU guarantees at least 8192, so this is
                // safe.
                //
                // # These MUST be the same limits the native oracle asks for
                // This was `downlevel_webgl2_defaults`, which is not a WebGPU floor at
                // all - it is the set a GL ES 3.0 backend can promise, and it is
                // strictly tighter than the `downlevel_defaults` the native renderer
                // (`vitaslop-native::wgpu_render`, `vitaslop-desktop::retail`) requests
                // over the identical `GxmRenderer` code. Two of the differences bite a
                // real title: `max_vertex_buffer_array_stride` 255 against 2048, and
                // `max_inter_stage_shader_variables` 15 against 16.
                //
                // Asking for less than native does not make the browser safer, it makes
                // it a DIFFERENT renderer - and silently, because a pipeline that
                // exceeds a limit is not a fallback the recompiler reports, it is an
                // invalid pipeline whose render pass draws nothing. A simple scene keeps
                // working, a demanding one goes black, and the fallback count stays zero.
                // The native path can only be the browser's pixel oracle if both devices
                // are built to the same floor.
                required_limits: vitaslop_platform::gpu::device_limits(&adapter),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            })
            .await
            .map_err(|e| JsValue::from_str(&format!("request_device: {e}")))?;

        // A WebGPU validation error is not an exception - it is reported out of band and
        // the offending object becomes invalid. Without a handler the browser silently
        // draws nothing and reports NOTHING, which is indistinguishable from a scene the
        // guest never submitted. Native's wgpu default panics on this; the browser has to
        // be told. See `vitaslop-platform`'s `report!` macro for the same lesson.
        // >>> AND IT IS INSTALLED AS A RAW JS HANDLER, NOT THROUGH `on_uncaptured_error`,
        // BECAUSE THAT ONE PANICS AND TAKES THE WORKER WITH IT.
        //
        // wgpu 30's `crate::Error::from_js` maps only `GPUValidationError` and
        // `GPUOutOfMemoryError` and ends in `panic!("Unexpected error")` for anything else -
        // which in practice is **`GPUInternalError`**, the error a driver raises when it
        // fails on a shader the validator already accepted. That is not hypothetical: an
        // Android PowerVR (img-tec D-series) device raised it on a retail title and the
        // panic killed the run worker four times over, so the ONE report that could have
        // named the bad pair was replaced by a wgpu backtrace.
        //
        // Handling it in JS means the error object never reaches that converter. A
        // `GPUInternalError` is exactly the case we most need reported - it is the device
        // telling us the shader is beyond it - and it must not be the case that crashes.
        match device.as_webgpu() {
            Some(raw) => {
                let cb = wasm_bindgen::closure::Closure::<dyn FnMut(web_sys::Event)>::new(
                    |ev: web_sys::Event| {
                        // `GPUUncapturedErrorEvent.error` is a `GPUError`, whose `message` is
                        // the device's own text. Read it reflectively: the concrete subclass
                        // (validation / out-of-memory / internal) is what wgpu chokes on, and
                        // naming it here is the diagnosis rather than a crash.
                        let err = js_sys::Reflect::get(&ev, &JsValue::from_str("error")).ok();
                        let kind = err
                            .as_ref()
                            .and_then(|e| js_sys::Reflect::get(e, &JsValue::from_str("constructor")).ok())
                            .and_then(|c| js_sys::Reflect::get(&c, &JsValue::from_str("name")).ok())
                            .and_then(|n| n.as_string())
                            .unwrap_or_else(|| "GPUError".into());
                        let msg = err
                            .and_then(|e| js_sys::Reflect::get(&e, &JsValue::from_str("message")).ok())
                            .and_then(|m| m.as_string())
                            .unwrap_or_default();
                        tracing::error!(
                            target: "vitaslop::gxm",
                            "WebGPU uncaptured error [{kind}]: {msg}"
                        );
                        // The message names the pipeline by its label, which is the shader-pair
                        // key. That is the only diagnosis a phone offers - and, more urgently,
                        // the only way to stop ONE refused pipeline invalidating every command
                        // buffer that binds it and blanking the whole frame. See
                        // `vitaslop_platform::gpu::note_device_error`.
                        vitaslop_platform::gpu::note_device_error(&kind, &msg);
                    },
                );
                raw.set_onuncapturederror(Some(cb.as_ref().unchecked_ref()));
                // Leaked deliberately: it must outlive the device, and the device outlives
                // the run. Dropping it would leave JS calling a freed closure.
                cb.forget();
            }
            // Not the WebGPU backend (a native build sharing this path): fall back to
            // wgpu's own hook, which is correct there - it is only the WEB converter that
            // panics on an unmapped class.
            None => device.on_uncaptured_error(std::sync::Arc::new(|e| {
                tracing::error!(target: "vitaslop::gxm", "WebGPU uncaptured error: {e}");
            })),
        }

        // >>> A LOST DEVICE IS THE END OF THE RUN, AND NOTHING USED TO SAY SO.
        //
        // When a WebGPU device is lost every object made from it becomes invalid: the
        // swapchain stops handing out textures, `get_current_texture` answers `Lost`, and
        // every draw, buffer write and bind-group build is silently discarded. The emulator
        // does not notice - the guest keeps executing, the capture keeps recording, the
        // encoder keeps being fed - so the run continues at full cost, forever, against a
        // BLACK CANVAS with no error anywhere. A player sees a hang; a log shows a healthy
        // frame rate. That is the worst shape a failure can have here and it is the one this
        // had [[vitaslop-fast-fail-no-silent-success]].
        //
        // The device is not re-obtained. Recovery would mean rebuilding the renderer and
        // every GPU object the frame's caches hold (pipelines, views, bind groups, the
        // resident geometry heap) from a state whose guest side has moved on, and a partial
        // rebuild renders a wrong picture rather than none - so the honest answer is to stop
        // and say why, in the copyable fatal box the device reports come out of.
        let lost: std::sync::Arc<std::sync::Mutex<Option<String>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        {
            let sink = lost.clone();
            device.set_device_lost_callback(move |reason, message| {
                let text = format!("{reason:?}: {message}");
                // Kept for `present` to turn into a fatal on the next frame. Reported HERE
                // too, because the callback can fire while the run is between presents and
                // the earliest possible word is the point.
                tracing::error!(target: "vitaslop::gxm", "WebGPU DEVICE LOST - {text}");
                if let Ok(mut slot) = sink.lock()
                    && slot.is_none() {
                        *slot = Some(text);
                    }
            });
        }

        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats[0];
        // The GXM decode yields final display-ready (sRGB-encoded) byte values, matching
        // the `Rgba8Unorm` software oracle. Render through a non-sRGB view so those bytes
        // land verbatim rather than getting a second sRGB encode (see the desktop
        // `RetailGfx` for the full note). WebGPU's preferred canvas format is normally
        // already non-sRGB, so this is usually a no-op in the browser.
        let render_format = format.remove_srgb_suffix();
        let view_formats = if render_format == format { vec![] } else { vec![render_format] };
        // OPAQUE if the platform offers it, rather than whatever it happens to list first.
        //
        // The guest's display buffer is an opaque picture: GXM's colour surface has no
        // meaningful alpha for the compositor, and whatever alpha our draws leave in the
        // framebuffer is a by-product of blending, not a transparency the page should honour.
        // Under `PreMultiplied` the browser composites the canvas against the page using
        // exactly that by-product, so a screen whose blending leaves alpha below 1 comes out
        // washed toward the page behind it - and it varies frame to frame, which reads as
        // flicker rather than as a wrong colour.
        //
        // Taking `alpha_modes[0]` hid this perfectly on every machine available here: desktop
        // adapters list `Opaque` first, so the wrong branch was never taken locally, while an
        // Android/PowerVR canvas commonly lists `PreMultiplied` first. That is the shape of
        // defect that only ever appears on the target device.
        let alpha_mode = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
            wgpu::CompositeAlphaMode::Opaque
        } else {
            caps.alpha_modes[0]
        };
        // The presentation oracle, off unless asked for. `COPY_SRC` is added to the surface
        // ONLY when the probe is on: it is a usage the canvas has to honour, and a page that
        // is not sampling its own output should not ask the platform for a capability it does
        // not use.
        let shot_frames: std::collections::VecDeque<u64> = {
            let mut v: Vec<u64> = vitaslop_runtime::knobs::var("VITASLOP_SHOT_FRAMES")
                .unwrap_or_default()
                .split(',')
                .filter_map(|f| f.trim().parse().ok())
                .collect();
            v.sort_unstable();
            v.into()
        };
        let probe_every = vitaslop_runtime::knobs::var("VITASLOP_PRESENT_PROBE")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|n| *n > 0)
            // Shots alone need the copy but no cadence: a period no run reaches.
            .or((!shot_frames.is_empty()).then_some(u32::MAX));
        let surface_usage = if probe_every.is_some() {
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC
        } else {
            wgpu::TextureUsages::RENDER_ATTACHMENT
        };
        // KEPT, not built inline: `present` has to be able to CONFIGURE THE SURFACE AGAIN
        // when the browser hands back `Outdated` (the canvas or its compositing changed) or
        // `Lost` (the swapchain died under a live device). Both are recoverable and both are
        // permanently black if the frame is merely skipped - see `PresentOutcome`.
        let surface_config = wgpu::SurfaceConfiguration {
            usage: surface_usage,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: WIDTH,
            height: HEIGHT,
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode,
            view_formats,
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);
        // What the SURFACE actually is, on the page, next to the adapter.
        //
        // Every field here is chosen from what the platform offers, so every one of them can
        // differ between the machine a change is written on and the phone it is judged on -
        // and all four change how the finished picture looks without changing a single draw.
        // A render defect that reproduces on one device and not the other is unfalsifiable
        // until these are visible, which is the position this cost two sessions.
        let surface_line = format!(
            "surface: format {format:?}, rendered through {render_format:?}, alpha {alpha_mode:?}, \
             present Fifo | offered formats {:?}, alpha modes {:?}",
            caps.formats, caps.alpha_modes,
        );
        logging::note(&surface_line);
        report.emit("surface", &surface_line);

        // Give the renderer a clock BEFORE it draws anything. See `perf_now`: without this the
        // encode phase split is zero here and reads as "encode costs nothing", on the one engine
        // where encode is 84% of the render.
        vitaslop_platform::gpu::set_wasm_clock(perf_now);
        let mut gxm = GxmRenderer::new(&device, &queue, render_format);
        // ONE sample per pixel, which is what the guest asks its display buffer for. How finely
        // a pass is rasterised is the guest's own call - it states samples-per-pixel per render
        // target with `SceGxmMultisampleMode`, and the renderer honours that - so a blanket
        // supersample here is a second, contradictory answer to a question already settled.
        // (This comment used to promise 2x for aliasing; the aliasing it described was measured
        // to be a depth problem, and 2x on this title's text came out very slightly SOFTER.)
        // `VITASLOP_BROWSER_SUPERSAMPLE` survives as a parity instrument against the software
        // oracle, not as a picture setting.
        gxm.set_supersample(supersample());
        let depth = make_depth(&device);
        let perf = global_performance().ok_or_else(|| JsValue::from_str("no performance clock"))?;
        let split_clock = Some(perf.clone());
        let probe = probe_every.map(|every| PresentProbe::new(&device, every, shot_frames));
        if probe.is_some() {
            tracing::warn!(
                target: "vitaslop::gxm",
                "VITASLOP_PRESENT_PROBE is on: the surface is sampled every {} presents and \
                 described in the diagnostics panel. This costs a full-surface copy and a \
                 buffer map on those frames.",
                probe_every.unwrap_or(0)
            );
        }
        // The surface's own description belongs in the PANEL, not only on the console.
        //
        // Every field in it is chosen from what the platform offers, so every one can differ
        // between the machine a change is written on and the phone it is judged on - which is
        // exactly the argument the line above it makes for printing it at all. It was emitted
        // to a `surface` element that only the desktop test pages define, so on a phone the
        // one report built for device-only render defects was invisible.
        let fps = FpsMeter::new(perf, report);
        let wb_max_age_ms = vitaslop_runtime::knobs::var("VITASLOP_RTT_WRITEBACK_MAX_AGE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(0.0);
        let scaler = present_scale::Scaler::new(&device, render_format);
        Ok(LivePlayback {
            surface,
            device,
            queue,
            gxm,
            builder: RenderSceneBuilder::new(),
            depth,
            render_format,
            surface_line,
            probe_bgra: matches!(
                format,
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
            ),
            fps,
            perf: split_clock,
            split: RenderSplit::default(),
            present_span: [0.0; 5],
            targets: probe.is_some().then(TargetProbe::new),
            pixel_tap: PixelTap::new(),
            scratch: None,
            writeback: RttWriteback::new(matches!(
                format,
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
            )),
            probe,
            last_probe: None,
            gpu_done_us: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(u64::MAX)),
            gpu_done_pending: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            gpu_in_flight: std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0)),
            wb_max_age_ms,
            wb_age_skips: 0,
            wb_age_skips_total: 0,
            wb_age_why: Default::default(),
            stall_armed_for: 0,
            queue_depth_limit: vitaslop_platform::knobs::var("VITASLOP_GPU_QUEUE_DEPTH")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(2),
            backpressure_skips: 0,
            backpressure_skips_total: 0,
            gpu_budget: vitaslop_platform::knobs::var("VITASLOP_GPU_BUDGET").map_or(true, |v| v.trim() != "0"),
            gpu_credit_ms: 0.0,
            gpu_credit_at: 0.0,
            gpu_seen_seq: 0,
            gpu_seq_at: 0.0,
            ts_pending_at: 0.0,
            gpu_budget_skips: 0,
            gpu_budget_skips_total: 0,
            pipes_in_flight: Default::default(),
            pipe_defer_since: 0.0,
            pipe_defer_skips_total: 0,
            pipe_defer_waits: 0,
            gpu_submits: Default::default(),
            gpu_lag_skips_total: 0,
            gpu_lag_seen: (0, 0, f64::MAX, 0.0, 0.0, 0, 0),
            early: EarlyStats::default(),
            gpu_burn: vitaslop_platform::knobs::var("VITASLOP_GPU_BURN")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(0),
            stall_arms_total: 0,
            presents_total: 0,
            lost,
            scaler,
            surface_config,
            offscreen,
            acquire_failures: 0,
            occluded: false,
        })
    }

    /// Render one freshly-executed FRAME - every scene the guest submitted between
    /// flips, in order - to the canvas through the general renderer.
    ///
    /// # One scene is not a frame
    /// This used to take the frame's LAST scene and draw that. A 3D title's frame is a
    /// chain: offscreen passes render the world and its intermediates, and a final pass
    /// composites them onto the display by SAMPLING them. The last scene IS that
    /// composite, so drawing it alone samples targets nothing ever rendered into - which
    /// on this title produced a live, correct HUD over a black world, with zero fallbacks
    /// and zero WebGPU errors, because nothing had gone wrong: the passes that draw the
    /// world were simply thrown away before the renderer saw them.
    ///
    /// A menu frame is one or two scenes, so the old code was right by accident
    /// everywhere cheap enough to check quickly, and wrong exactly where it mattered.
    /// The native oracle has always gone through `encode_chain`
    /// (`vitaslop-desktop::RetailGfx::present`, `WgpuRenderer::render_frame`); this is
    /// the same call over the same renderer, which is what makes the two comparable.
    /// # Where the time goes, and why it is split HERE
    /// Mid-race this call costs about as much as the whole guest frame, and "render 32 ms"
    /// names no cause: BUILD (turning captured GXM scenes into render scenes, pure Rust in
    /// wasm), ENCODE (`encode_chain` - every pipeline, bind group, buffer write and draw,
    /// each one a call across the wasm/JS boundary into WebGPU), and SUBMIT/PRESENT (the
    /// queue and the swapchain) have completely different fixes, and the boundary one is
    /// the one this project has been caught by before
    /// [[vitaslop-browser-host-call-cost]]. Timed unconditionally - the clock is already
    /// read either side of `present` for the perf window, so this is three more reads on a
    /// path that costs tens of milliseconds.
    /// `display` is the `(width, height)` the guest declared to `sceDisplaySetFrameBuf`, which
    /// is what the frame is projected against. A title may declare a buffer SMALLER than the
    /// panel and let the display controller stretch it; projecting such a frame against the
    /// panel would put the whole picture in the top-left corner. The canvas is a fixed size
    /// and the surface stretches whatever is rendered into it, so passing the declared size
    /// here IS the hardware's upscale.
    /// The render-target readbacks that have landed since the last call. See `RttWriteback`.
    fn take_writebacks(&mut self) -> Vec<(u32, u32, u32, Vec<u8>, vitaslop_runtime::capture::ColorSurface)> {
        self.writeback.take()
    }

    async fn present(
        &mut self,
        scenes: &[Scene],
        display: (u32, u32),
        presents: &[u32],
    ) -> PresentOutcome {
        // Scenes completed at their own `sceGxmEndScene` are not rendered again - their
        // target already holds the image (see `Scene::completed_early`). The write-back
        // capture below still sees ALL of them: a target completed early is still one the
        // frame rendered into, and its later renders reach guest memory only this way.
        let all_scenes: &[Scene] = scenes;
        // Names the renderer's GPU measurements by guest frame - see `set_frame_tag`.
        vitaslop_platform::gpu::set_frame_tag(vitaslop_runtime::sched::current_frame() as u64);
        // `VITASLOP_PRESENT_LOG=<frames>`: for the first N frames, one note per present - what
        // the guest flipped and what each scene rendered into. The question it answers is the
        // one a black screen cannot: was the buffer on screen ever drawn, and by which frame.
        {
            static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
            let n = *N.get_or_init(|| {
                vitaslop_runtime::knobs::var("VITASLOP_PRESENT_LOG").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
            });
            let f = vitaslop_runtime::sched::current_frame();
            if f < n {
                let sc: Vec<String> = scenes
                    .iter()
                    .map(|s| match s.color.as_ref() {
                        Some(c) => format!("{:#x}:{}x{}/{}d{}", c.data_addr, c.width, c.height, s.draws.len(), if s.completed_early { "E" } else { "" }),
                        None => format!("none/{}d", s.draws.len()),
                    })
                    .collect();
                let pr: Vec<String> = presents.iter().map(|a| format!("{a:#x}")).collect();
                web_sys::console::log_1(&JsValue::from_str(&format!("presentlog f{f} flipped [{}] scenes [{}]", pr.join(" "), sc.join(" "))));
            }
        }
        // `VITASLOP_DRAW_NOTE_AT=<frame>[,<frame>...]`: every draw of those frames, as the
        // renderer is handed it - program, blend, vertices, uniforms and each bound texture's
        // bytes - onto the console (a device-runner live job forwards it). For a draw that comes
        // out wrong on a device with no capture tooling.
        {
            static AT: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
            let at = AT.get_or_init(|| {
                vitaslop_runtime::knobs::var("VITASLOP_DRAW_NOTE_AT")
                    .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
                    .unwrap_or_default()
            });
            let f = vitaslop_runtime::sched::current_frame();
            // The FIRST present at or after each listed frame: a present does not land on every
            // guest frame (the desktop's skipped both frames a phone run dumped).
            static DONE: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
            let due = at.iter().copied().filter(|&a| f >= a && !DONE.lock().unwrap().contains(&a)).max();
            if let Some(a) = due {
                DONE.lock().unwrap().extend(at.iter().copied().filter(|&x| x <= a));
                let say = |t: String| web_sys::console::log_1(&JsValue::from_str(&format!("drawnote f{f} {t}")));
                // `VITASLOP_DRAW_NOTE_TARGET=<w>x<h>`: only the scenes rendering into a target of
                // that size - a whole frame's dump is too big to bring back from a phone.
                static ONLY: std::sync::OnceLock<Option<(u32, u32)>> = std::sync::OnceLock::new();
                let only = *ONLY.get_or_init(|| {
                    let v = vitaslop_runtime::knobs::var("VITASLOP_DRAW_NOTE_TARGET").ok()?;
                    let (w, h) = v.trim().split_once('x')?;
                    Some((w.parse().ok()?, h.parse().ok()?))
                });
                for (si, sc) in scenes.iter().enumerate() {
                    if only.is_some_and(|(w, h)| sc.color.as_ref().is_none_or(|c| (c.width, c.height) != (w, h))) {
                        continue;
                    }
                    say(format!(
                        "scene {si} target {:?} draws {} early {}",
                        sc.color.as_ref().map(|c| (format!("{:#x}", c.data_addr), c.width, c.height)),
                        sc.draws.len(),
                        sc.completed_early
                    ));
                    for (di, d) in sc.draws.iter().enumerate() {
                        let fl = |b: &[u8], n: usize| -> String {
                            b.chunks_exact(4).take(n).map(|c| format!("{:.4}", f32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect::<Vec<_>>().join(",")
                        };
                        let rs = &d.render_state;
                        say(format!(
                            "  draw {di}: prim {} idx {} fmt {} vtx {}B stride {} fprog {:#x} ({}B) vprog {}B exposure {} blend mask {:#x} func {}/{} src {}/{} dst {}/{} fpEnable {}/{} depthFunc {} stencilFunc {} viewport {:?}",
                            d.primitive, d.index_count, d.index_format, d.vertices.len(), d.vertex_stride,
                            d.fragment_program_header, d.fprog.len(), d.vprog.len(), d.exposure,
                            d.blend.color_mask, d.blend.color_func, d.blend.alpha_func, d.blend.color_src, d.blend.alpha_src,
                            d.blend.color_dst, d.blend.alpha_dst, rs.front_fragment_program_enable, rs.back_fragment_program_enable,
                            rs.front_depth_func, rs.front_stencil_func, rs.viewport
                        ));
                        say(format!("    vertices(f32) [{}]", fl(&d.vertices, 24)));
                        say(format!("    vertices(hex) {}", d.vertices.iter().take(96).map(|b| format!("{b:02x}")).collect::<String>()));
                        say(format!(
                            "    attributes [{}]",
                            d.attributes.iter().map(|a| format!("stream {} off {} fmt {} n {} reg {}", a.stream_index, a.offset, a.format, a.component_count, a.reg_index)).collect::<Vec<_>>().join("; ")
                        ));
                        let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
                        say(format!("    vprog {}", hex(&d.vprog)));
                        say(format!("    fprog {}", hex(&d.fprog)));
                        say(format!("    fprog_patched_vprog {}", hex(&d.fprog_patched_vprog)));
                        say(format!("    uniforms {} [{}]", d.uniforms.len(), d.uniforms.iter().take(48).map(|u| format!("{u:.4}")).collect::<Vec<_>>().join(",")));
                        // The fragment SA bank (the recompiled shader's `@group(1)` uniform) and the
                        // vertex one, as bytes - `uniforms` above is the VERTEX default buffer only.
                        say(format!("    frag_sa addr {:#x} {}B {}", d.frag_sa_addr, d.frag_sa.len(), hex(&d.frag_sa[..d.frag_sa.len().min(256)])));
                        say(format!("    vert_sa {}B {}", d.vert_sa.len(), hex(&d.vert_sa[..d.vert_sa.len().min(256)])));
                        for t in d.textures.iter().chain(d.vertex_textures.iter()) {
                            let nz = t.pixels.iter().filter(|b| **b != 0).count();
                            let head: String = t.pixels.iter().take(24).map(|b| format!("{b:02x}")).collect();
                            say(format!(
                                "    tex unit {} fmt {:#x} swz {:#x} type {:#x} {}x{} stride {} levels {} addr {:#x} bytes {} nonzero {} head {}",
                                t.unit, t.base_format, t.swizzle, t.tex_type, t.width, t.height, t.stride, t.levels, t.data_addr, t.pixels.len(), nz, head
                            ));
                            if vitaslop_runtime::knobs::flag("VITASLOP_DRAW_NOTE_TEX") {
                                let hex: String = t.pixels.iter().map(|b| format!("{b:02x}")).collect();
                                say(format!("    texbytes {:#x} {hex}", t.data_addr));
                            }
                        }
                    }
                }
            }
        }
        let owned: Vec<Scene>;
        let scenes: &[Scene] = if scenes.iter().any(|s| s.completed_early) {
            owned = scenes.iter().filter(|s| !s.completed_early).cloned().collect();
            &owned
        } else {
            scenes
        };
        let clock = |p: &Option<web_sys::Performance>| p.as_ref().map(|p| p.now()).unwrap_or(0.0);
        // Asked BEFORE any work: once the device is lost, building scenes and encoding a
        // command buffer is pure cost against a picture that cannot be drawn.
        if let Some(why) = self.lost.lock().ok().and_then(|s| s.clone()) {
            return PresentOutcome::Fatal(format!(
                "THE WebGPU DEVICE WAS LOST and every GPU object built from it is invalid, so \
                 nothing this run draws from here can reach the screen. The run is over.\n  \
                 reason: {why}\n  {}\n  Reload the page to start again. If this repeats on the \
                 same scene it is this renderer's fault, not the browser's: a device is lost \
                 when a driver faults or the GPU process is reset, and the shader or the \
                 allocation that did it is in the frame before this one.",
                self.surface_line
            ));
        }
        // >>> THE QUEUE-DEPTH BOUND. Before `begin_frame`, before `build`, before the acquire:
        // >>> a frame we are not going to submit must cost NOTHING, and every one of those
        // >>> steps is real work whose only product is a command buffer for a queue that is
        // >>> already too deep. See `gpu_in_flight` for the measurement this exists for.
        if self.queue_depth_limit > 0 && self.stall_armed_for > 0 {
            use std::sync::atomic::Ordering::Relaxed;
            let depth = self.gpu_in_flight.load(Relaxed);
            if depth >= self.queue_depth_limit {
                self.backpressure_skips += 1;
                self.backpressure_skips_total += 1;
                // >>> A DECLINE SPENDS THE ARM. The arm is decayed after a SUBMIT, and a
                // declined present makes none - so without this a bound whose depth does not
                // come down declines every present until the safety valve fires, which is
                // exactly how one 118 ms write cost 215 frames. See `STALL_ARM_PRESENTS`.
                self.stall_armed_for = self.stall_armed_for.saturating_sub(1);
                // The safety valve - see `backpressure_skips`. A run this long means the
                // callbacks have stopped arriving, and refusing to draw forever because a
                // promise was dropped is a worse failure than a deep queue.
                if self.backpressure_skips >= BACKPRESSURE_SKIP_CAP {
                    tracing::warn!(
                        target: "vitaslop::gxm",
                        "GPU BACKPRESSURE: {} presents in a row declined because {depth} \
                         submit(s) are still in flight, which means `on_submitted_work_done` \
                         has stopped reporting - the depth counter can no longer come down on \
                         its own. Overriding the bound and drawing this frame. If this repeats, \
                         the bound is not measuring anything and `VITASLOP_GPU_QUEUE_DEPTH=0` \
                         turns it off.",
                        self.backpressure_skips
                    );
                    self.backpressure_skips = 0;
                    self.gpu_in_flight.store(0, Relaxed);
                } else {
                    return PresentOutcome::Skipped;
                }
            } else {
                self.backpressure_skips = 0;
            }
        }
        // >>> THE GPU BUDGET - see `gpu_budget`. Same place and same reason as the depth bound:
        // a frame we will not submit must cost nothing.
        if self.gpu_budget && !self.fps.paused {
            // Collect a readback that landed since the last present - including one that landed
            // while presents were being declined, which is what lets a hold on a stale reading end.
            self.poll_timestamps();
            // AGE AND DEPTH, not age alone: a worker that blocked for a while (the fast-forward
            // hand-off, a load's shader builds) dispatches no callbacks meanwhile, so its one or
            // two outstanding submits AGE with the GPU idle. MEASURED (`ec3-none`, a football title): the
            // age rule alone declined 304 presents of a healthy run, 259 of them in the 300
            // frames after fast-forward. A real backlog is many submits deep.
            // >>> THE AGE IS YIELDED TIME, NOT WALL TIME. A callback reaches this worker only
            // while it is yielded, so a worker that ran 150 ms ticks (the fast-forward hand-off,
            // a load's shader builds) saw its submits "age" with the GPU idle: MEASURED on a
            // healthy football-title run with the GPU at 15 ms a frame, wall-time age (even with depth
            // and a persist-across-a-yield rule) declined 144 presents at the hand-off and ~100
            // at a load. Yielded time since the submit is the delivery opportunity the callback
            // has had; if it has had 150 ms of it and still not come, the queue is deep.
            let yielded = worker_yielded_ms();
            // >>> AND ONLY A LAG THE GPU'S OWN CLOCK CAN ACCOUNT FOR. With a timestamp reading
            // of `ms` a frame, `depth` unfinished submits are about `depth * ms` of GPU work; a
            // lag far beyond that is not work the GPU is behind on - it is the browser's GPU
            // process busy with something else (compiling the pipelines a new character or
            // stage brings) or its callbacks arriving late, and declining presents shortens
            // neither. MEASURED on the phone, a fighting title (jobs 065/066): the rule declined 158 presents
            // with the GPU at 3.7 ms a frame and work-done latency 15 ms; with the budget off the
            // sub-20 fps readings fell from 11 to 3 (the loads) and p10 fps rose 28 -> 39, with
            // no backlog building. A baseball title's real 14 s queue at 35 ms a frame still trips it.
            let gpu_ms = self.gxm.ts_latest().map(|(ms, _)| ms).filter(|ms| *ms > 0.0);
            let (depth, age) = self
                .gpu_submits
                .lock()
                .ok()
                .map_or((0, 0.0), |q| (q.len(), q.front().map_or(0.0, |&(_, y)| yielded - y)));
            // The queued frames' own GPU time must EXPLAIN the lag: a queue that is `depth`
            // frames of `ms` each has at most `depth * ms` of work in it, and a backlog is the GPU
            // busy the whole time, so it ages about that fast. A lag many times longer is the
            // GPU waiting on something else - MEASURED on the desktop browser (a golf title's loads):
            // 35 submits at 2.2 ms a frame, the oldest 1,547 ms old = the browser compiling the
            // new pipelines those submits need. Declining presents shortens none of that.
            let lag = depth >= GPU_LAG_DEPTH
                && age > GPU_LAG_MS
                && gpu_ms.is_none_or(|ms| depth as f64 * ms >= 0.5 * age);
            if lag {
                let f = vitaslop_runtime::sched::current_frame();
                let g = &mut self.gpu_lag_seen;
                let ms = gpu_ms.unwrap_or(0.0);
                if g.0 == 0 {
                    g.5 = f;
                }
                *g = (g.0 + 1, g.1.max(depth), g.2.min(ms), g.3.max(ms), g.4.max(age), g.5, f);
            }
            if lag && self.gxm.ts_latest().is_none() && self.gpu_budget_skips < BACKPRESSURE_SKIP_CAP {
                self.gpu_budget_skips += 1;
                self.gpu_budget_skips_total += 1;
                self.gpu_lag_skips_total += 1;
                return PresentOutcome::Skipped;
            }
            if let (Some((ms, seq)), Some(now)) = (self.gxm.ts_latest(), now_ms()) {
                let dt = if self.gpu_credit_at > 0.0 { now - self.gpu_credit_at } else { 0.0 };
                self.gpu_credit_at = now;
                // Capped, so an idle stretch (a load, a pause) cannot bank a burst of frames.
                self.gpu_credit_ms = (self.gpu_credit_ms + dt).min((2.0 * ms).max(40.0));
                if seq != self.gpu_seen_seq || self.gpu_seq_at == 0.0 {
                    self.gpu_seen_seq = seq;
                    self.gpu_seq_at = now;
                }
                let over = ms > 0.0 && self.gpu_credit_ms < ms;
                // >>> STALE MEANS THE GPU HAS NOT FINISHED WORK A SECOND OLD - NOT THAT A READBACK
                // >>> IS LATE. The rule read "a readback is one round trip, so a second without
                // one is a queue", and on the phone that premise is false: its MAP callbacks
                // arrive ~1 s late (dump 2: RTT copies 912 ms after capture on average, 6186 ms
                // worst) while its WORK-DONE callbacks take 34 ms and the GPU runs 23 ms a frame
                // of a 60 ms tick. The rule fired on the late map with the GPU idle and declined
                // 88 presents of 129 ticks - 0.23 presents per tick, the "bad fps" the user sees.
                // A real backlog shows in BOTH clocks; so a late readback now declines only while
                // the oldest present-submit has also gone a second of yielded time (the lag rule's
                // clock, see above) without the GPU reporting it done. And only while a readback
                // is actually IN FLIGHT: a declined present encodes no timestamps, so "no new
                // measurement for a second" would otherwise hold for as long as the declines do.
                let pending = self.gxm.ts_pending();
                if !pending {
                    self.ts_pending_at = 0.0;
                } else if self.ts_pending_at == 0.0 {
                    self.ts_pending_at = now;
                }
                // `VITASLOP_GPU_STALE_OLD=1` is the arm back: a second since the measurement
                // last MOVED, whatever the GPU reports.
                let stuck = if gpu_stale_old() {
                    ms >= GPU_HEAVY_MS && now - self.gpu_seq_at > GPU_STALE_MS
                } else {
                    ms >= GPU_HEAVY_MS
                        && pending
                        && now - self.ts_pending_at > GPU_STALE_MS
                        && self.gpu_submits.lock().ok().is_some_and(|q| {
                            q.front().is_some_and(|&(_, y)| yielded - y > GPU_STALE_MS)
                        })
                };
                if (over || stuck || lag) && self.gpu_budget_skips < BACKPRESSURE_SKIP_CAP {
                    self.gpu_budget_skips += 1;
                    self.gpu_budget_skips_total += 1;
                    if lag && !over && !stuck {
                        self.gpu_lag_skips_total += 1;
                    }
                    return PresentOutcome::Skipped;
                }
                self.gpu_budget_skips = 0;
                self.gpu_credit_ms -= ms;
            }
        }
        // >>> THE WRITEBACK AGE BOUND - see `wb_max_age_ms`. Same place and same reason as the
        // depth bound above: a frame we will not submit must cost nothing.
        if self.wb_max_age_ms > 0.0 && !self.fps.paused {
            if let Some((addr, w, h, age)) =
                self.writeback.oldest_in_flight().filter(|o| o.3 > self.wb_max_age_ms)
                && self.wb_age_skips < BACKPRESSURE_SKIP_CAP {
                    self.wb_age_skips += 1;
                    self.wb_age_skips_total += 1;
                    let e = self.wb_age_why.entry((addr, w, h)).or_insert((0, 0.0, 0));
                    e.0 += 1;
                    e.1 = f64::max(e.1, age);
                    e.2 = self.writeback.in_flight.len();
                    return PresentOutcome::Skipped;
                }
            self.wb_age_skips = 0;
        }
        let t0 = clock(&self.perf);
        // Tell the builder a new frame starts here. Its texture cache needs the boundary to
        // know what is in use right now and how big one frame's working set is; without it the
        // cache cannot tell a texture it is about to need again from one it is finished with.
        self.builder.begin_frame();
        let built: Vec<_> = scenes.iter().map(|s| self.builder.build(s)).collect();
        let t_built = clock(&self.perf);
        // A frame whose new pipelines are still compiling is declined, not waited for - see
        // `warm_pipelines`. After the build, like the acquire arms below: its scenes are carried.
        let warmed = self.warm_pipelines(&built, "present", !self.fps.paused).await;
        let t1 = clock(&self.perf);
        self.present_span[0] += t_built - t0;
        self.present_span[1] += t1 - t_built;
        let Some(pipe_wait) = warmed else {
            return PresentOutcome::Skipped;
        };
        let draws: usize = built.iter().map(|b| b.draws.len()).sum();
        // >>> EVERY VARIANT IS ANSWERED, AND THREE OF THEM ARE NOT "SKIP THE FRAME".
        //
        // `Outdated` and `Lost` do not clear themselves: a surface in either state answers the
        // same way for every subsequent frame, so a bare skip is a permanently black canvas
        // that costs a full frame of guest and encode work to produce. Both are recoverable by
        // configuring the surface again - which is why `surface_config` is kept - and the
        // recovery is bounded: if a run of presents in a row cannot acquire, the swapchain is
        // not coming back and continuing is the failure this refuses.
        // >>> THE CANVAS IS SIZED TO THE SCREEN'S OWN PIXELS - see `present_scale`. Resized here,
        // before the acquire, so the texture handed out is already the new size.
        {
            let mut want = OUTPUT_SIZE.with(|c| c.get());
            // `VITASLOP_OUTPUT_SIZE=<w>x<h>`: the size a page that sends none (the debug and
            // runner pages) renders at - how the scale is checked without the product page.
            if want == (0, 0) {
                static FORCED: std::sync::OnceLock<Option<(u32, u32)>> = std::sync::OnceLock::new();
                if let Some(f) = *FORCED.get_or_init(|| {
                    let v = vitaslop_runtime::knobs::var("VITASLOP_OUTPUT_SIZE").ok()?;
                    let (w, h) = v.trim().split_once('x')?;
                    Some((w.parse().ok()?, h.parse().ok()?))
                }) {
                    want = f;
                }
            }
            let want = if want.0 == 0 || want.1 == 0 || self.offscreen.is_none() { (WIDTH, HEIGHT) } else { want };
            if (self.surface_config.width, self.surface_config.height) != want {
                if let Some(c) = self.offscreen.as_ref() {
                    c.set_width(want.0);
                    c.set_height(want.1);
                }
                self.surface_config.width = want.0;
                self.surface_config.height = want.1;
                self.surface.configure(&self.device, &self.surface_config);
            }
        }
        // A playbook that watches the screen (`cue.pixels`) reads the surface back, which needs
        // `COPY_SRC` - asked for only once one does (see `surface_usage` at construction). A copy
        // from a surface without it invalidates the frame's WHOLE command buffer: nothing renders.
        if playbook::wants_pixels() && !self.surface_config.usage.contains(wgpu::TextureUsages::COPY_SRC) {
            self.surface_config.usage |= wgpu::TextureUsages::COPY_SRC;
            self.surface.configure(&self.device, &self.surface_config);
        }
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) => {
                self.acquire_failures = 0;
                self.occluded = false;
                t
            }
            // Acquired, but the texture no longer matches the surface. Render it - a slightly
            // stale frame beats none - and reconfigure so the next one matches.
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
                self.acquire_failures = 0;
                self.occluded = false;
                self.surface.configure(&self.device, &self.surface_config);
                t
            }
            // >>> OCCLUDED IS THE ONE ARM THAT NEVER ESCALATES, and that is deliberate: a
            // backgrounded tab is occluded for as long as the user is looking at something
            // else, which is minutes, not frames. Counting it toward the give-up limit would
            // end a healthy run for the crime of being in another tab. It is still reported,
            // because "the emulator is running full tilt while nothing is on screen" is worth
            // knowing, and the counter is left alone so a real failure is not masked by it.
            wgpu::CurrentSurfaceTexture::Occluded => {
                self.note_occluded();
                return PresentOutcome::Skipped;
            }
            // A transient that clears on its own - unless it does not, which is a swapchain
            // that has stopped producing and a black screen for the rest of the run.
            wgpu::CurrentSurfaceTexture::Timeout => {
                self.acquire_failures += 1;
                if let Some(fatal) = self.acquire_gave_up("Timeout") {
                    return fatal;
                }
                return PresentOutcome::Skipped;
            }
            // Recoverable, but only by acting: reconfigure and take the next frame.
            other @ (wgpu::CurrentSurfaceTexture::Outdated
            | wgpu::CurrentSurfaceTexture::Lost) => {
                self.acquire_failures += 1;
                if let Some(fatal) = self.acquire_gave_up(&format!("{other:?}")) {
                    return fatal;
                }
                tracing::warn!(
                    target: "vitaslop::gxm",
                    "the surface came back {other:?} - configuring it again and skipping this \
                     frame ({} in a row)",
                    self.acquire_failures
                );
                self.surface.configure(&self.device, &self.surface_config);
                return PresentOutcome::Skipped;
            }
            // A validation error INSIDE the acquire. That is this renderer's own bug (a
            // surface configured with something the device will not take), it does not clear,
            // and nothing else would ever print it.
            wgpu::CurrentSurfaceTexture::Validation => {
                return PresentOutcome::Fatal(format!(
                    "THE SURFACE REFUSED TO HAND OUT A TEXTURE with a VALIDATION error, which \
                     means this renderer configured it with something this device will not \
                     accept. Nothing can be drawn and the run is over.\n  {}",
                    self.surface_line
                ));
            }
        };
        let t_acq = clock(&self.perf);
        self.present_span[2] += t_acq - t1;
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.render_format),
            ..Default::default()
        });
        // The picture renders into the 960x544 STAGE when the canvas is any other size, and is
        // scaled onto it at the end; at 960x544 it renders straight into the canvas as before.
        let (out_w, out_h) = (frame.texture.width(), frame.texture.height());
        let scaled = (out_w, out_h) != (WIDTH, HEIGHT);
        if scaled {
            self.scaler.stage(&self.device, self.render_format, WIDTH, HEIGHT);
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        // Which buffers the guest flipped while these scenes were captured - see
        // `GxmRenderer::set_presented`.
        // Collect the GPU timestamps of whichever earlier frame's readback has completed.
        self.poll_timestamps();
        self.gxm.set_presented(presents);
        // >>> WHAT THIS PRESENT IS ABOUT TO DRAW, ON A FRAME THAT DRAWS ALMOST NOTHING.
        //
        // A frame that reaches the canvas as a flat clear with one small tile in a corner is
        // the hardest kind of render bug to place from a screenshot: the geometry on screen
        // says nothing about which of the display size, the surface size or the scene's own
        // target is the one that is wrong. This says all three, on exactly the frames where it
        // matters (few draws), so the answer arrives with the reproduction instead of after it.
        // Reported once per DISTINCT geometry, at any draw count: the frame that goes wrong
        // is not always a sparse one, and a per-frame line on the present path is its own
        // performance defect. One line per shape means an unusual shape is visible in the log
        // whether it happened once or a thousand times.
        let report_geometry = {
            use std::collections::HashSet;
            use std::sync::Mutex;
            static SEEN: Mutex<Option<HashSet<String>>> = Mutex::new(None);
            let key = format!(
                "{}x{}|{}x{}|{}",
                display.0,
                display.1,
                frame.texture.width(),
                frame.texture.height(),
                scenes
                    .iter()
                    .map(|s| match &s.color {
                        Some(c) => format!("{}x{}", c.width, c.height),
                        None => "no-colour".to_string(),
                    })
                    .collect::<Vec<_>>()
                    .join(","),
            );
            SEEN.lock().map(|mut g| g.get_or_insert_with(HashSet::new).insert(key)).unwrap_or(false)
        };
        if report_geometry {
            // `display` is also `tracing::field::display` inside the macro, so the tuple is
            // unpacked out here rather than indexed in there.
            let (dw, dh) = display;
            let (sw, sh) = (frame.texture.width(), frame.texture.height());
            let targets: Vec<String> = scenes
                .iter()
                .map(|s| match &s.color {
                    Some(c) => format!("{}x{}", c.width, c.height),
                    None => "no-colour".to_string(),
                })
                .collect();
            // STATUS, not a warning: an unusual geometry is worth seeing but is not by itself
            // a defect, and a warning means we owe a fix [[vitaslop-a-warning-means-we-owe-a-fix]].
            tracing::info!(
                target: "vitaslop::status",
                "present with {draws} draw(s): display {dw}x{dh}, surface texture {sw}x{sh}, scene colour target(s) [{}]",
                targets.join(", "),
            );
        }
        let (target_view, target_tex) = match self.scaler.current().filter(|_| scaled) {
            Some(st) => (&st.view, &st.texture),
            None => (&view, &frame.texture),
        };
        self.gxm.encode_chain(
            &self.device,
            &self.queue,
            &mut encoder,
            target_view,
            &self.depth,
            &built,
            display.0,
            display.1,
            target_tex.width(),
            target_tex.height(),
            CLEAR,
            // The canvas texture (or the stage standing in for it), so a draw whose fragment
            // program reads the DESTINATION colour is served on the arms that render straight
            // into it.
            Some(target_tex),
        );
        let t2 = clock(&self.perf);
        // Sample the surface BEFORE it is presented - once presented it is no longer ours to
        // read. The copy rides the same encoder, so it costs no extra submit.
        self.presents_total += 1;
        let guest_frame = vitaslop_runtime::sched::current_frame();
        // A shot the playbook just named is this present (frame 0 = due now).
        if playbook::take_shot_request()
            && let Some(probe) = self.probe.as_mut()
        {
            probe.shots.push_front(0);
        }
        let sampling = self.probe.as_ref().is_some_and(|p| p.wants(self.presents_total, guest_frame));
        if playbook::wants_pixels() && target_tex.usage().contains(wgpu::TextureUsages::COPY_SRC) {
            self.pixel_tap.capture(&self.device, &mut encoder, target_tex);
        }
        if sampling {
            let n = self.presents_total;
            if let Some(probe) = self.probe.as_mut() {
                probe.capture(&mut encoder, target_tex, n, guest_frame);
            }
            // The offscreen targets of the SAME frame, so the chain and the surface describe
            // one picture rather than two moments.
            // Its OWN guard, not the present probe's: see `TargetProbe::wants`.
            if let Some(tp) = self.targets.as_mut().filter(|t| t.wants()) {
                let list = self.gxm.rtt_targets();
                tp.capture(&self.device, &mut encoder, &list, n);
            }
        }
        // This frame's GPU timestamps ride the same submit; the map is asked for after it.
        // See `GpuTimestamps` - the GPU TIME panel line is the number the latency below
        // cannot give.
        // The small offscreen targets go back to the guest. Same encoder, no extra submit.
        {
            // The float targets too - see `rtt_writeback::encode_row_float`.
            let mut list = self.gxm.rtt_targets();
            list.extend(self.gxm.rtt_float_targets());
            self.writeback.capture(&self.device, &mut encoder, &list, all_scenes);
        }
        if scaled {
            self.scaler.encode(&self.queue, &mut encoder, &view, out_w, out_h);
        }
        self.gxm.gpu_burn(&self.device, &mut encoder, self.gpu_burn);
        self.gxm.ts_finish_chain(&mut encoder);
        // >>> `submit` IS FIVE DIFFERENT THINGS AND THEY HAVE FIVE DIFFERENT FIXES.
        //
        // MEASURED on the user's phone, one gameplay window: `submit 3.7 ms` of a 5.7 ms
        // render, with `arena write 0.2 ms` and the GPU's own timestamp query reading 11.5 ms
        // against a 20.4 ms period - so the GPU was idle 44% of the period and the renderer
        // was still spending 3.7 ms a frame in a term with NO breakdown at all. A number that
        // large with no parts cannot name a fix. The span covers the probe/write-back copies,
        // `encoder.finish()` (Dawn's validation of the whole command buffer),
        // `queue.submit` (the crossing that hands it over), the map/poll bookkeeping, and
        // `queue.present` (which on a FIFO surface is where a vsync wait would land). Each is
        // two clock reads once per present, so the split is always on.
        let ts_cap = clock(&self.perf);
        let cmd = encoder.finish();
        let ts_fin = clock(&self.perf);
        self.queue.submit([cmd]);
        let ts_sub = clock(&self.perf);
        // >>> THE DEPTH COUNTER GOES UP HERE AND COMES DOWN IN A CALLBACK, and this promise is
        // >>> registered on EVERY submit - unlike the latency one below, which deliberately
        // >>> does not stack. A counter that skipped a submit would under-count the queue and
        // >>> the bound would let it grow again. See `gpu_in_flight`.
        {
            use std::sync::atomic::Ordering::Relaxed;
            let depth = self.gpu_in_flight.fetch_add(1, Relaxed) + 1;
            // >>> PUBLISH THE DEPTH WHERE THE STALL REPORT CAN READ IT. A blocked
            // `queue.write_buffer` is explained one way if two submits are outstanding and a
            // completely different way if none are, and the platform layer that times the write
            // cannot see this counter. See `gpu::GPU_SUBMITS_IN_FLIGHT`.
            vitaslop_platform::gpu::GPU_SUBMITS_IN_FLIGHT.store(depth as u64, Relaxed);
            let inflight = self.gpu_in_flight.clone();
            let submits = self.gpu_submits.clone();
            if let (Ok(mut q), Some(t)) = (submits.lock(), now_ms()) {
                // Bounded: a device whose callbacks stop would otherwise grow this forever.
                if q.len() >= 64 {
                    q.pop_front();
                }
                q.push_back((t, worker_yielded_ms()));
            }
            self.queue.on_submitted_work_done(move || {
                if let Ok(mut q) = submits.lock() {
                    q.pop_front();
                }
                // `fetch_update` rather than `fetch_sub`: the safety valve above can zero the
                // counter while promises are still outstanding, and an unsigned wrap there
                // would put the depth at four billion and decline every present for the rest
                // of the run - the exact failure the valve exists to prevent.
                let left = inflight
                    .fetch_update(Relaxed, Relaxed, |d| Some(d.saturating_sub(1)))
                    .map_or(0, |d| d.saturating_sub(1));
                vitaslop_platform::gpu::GPU_SUBMITS_IN_FLIGHT.store(left as u64, Relaxed);
            });
        }
        // >>> ARM OR DECAY THE QUEUE-DEPTH BOUND, from the writes THIS frame actually made.
        //
        // After the submit, so every `write_buffer` of the frame is accounted for, and read
        // through a take-and-clear so a stall is counted once rather than arming forever off a
        // register nobody resets. See `stall_armed_for` for the measurement that made the
        // unconditional bound a regression.
        {
            let worst_us = vitaslop_platform::gpu::take_worst_write_us();
            if worst_us >= STALL_WRITE_US {
                if self.stall_armed_for == 0 {
                    tracing::warn!(
                        target: "vitaslop::gxm",
                        "GPU BACKPRESSURE ARMED: a single `queue.write_buffer` blocked for {:.1} ms. A copy of this size costs microseconds, so the thread was waiting on the staging ring to retire - which means the GPU queue is deep enough that the worker stops turning its event loop. Presents beyond {} in flight will be declined for the next {} presents.",
                        worst_us as f64 / 1000.0,
                        self.queue_depth_limit,
                        STALL_ARM_PRESENTS,
                    );
                }
                self.stall_armed_for = STALL_ARM_PRESENTS;
                self.stall_arms_total += 1;
            } else {
                self.stall_armed_for = self.stall_armed_for.saturating_sub(1);
            }
        }
        self.gxm.ts_map_after_submit();
        // >>> HOW FAR BEHIND THE GPU IS, WHICH NOTHING ELSE IN THIS PANEL CAN SAY.
        //
        // MEASURED on the target device, one title's race: `arena write` was 10.8 ms of a
        // 20.4 ms render, with a SINGLE 204 KB `queue.write_buffer` blocking 277 ms and an 8 KB
        // one blocking 667 ms over the run. No byte count explains that - the thread is waiting
        // on the queue to drain. But WHY it is draining slowly has two answers that need
        // OPPOSITE fixes, and the renderer's own counters cannot tell them apart:
        //
        //  * THE GPU IS SATURATED. Then the writes are merely where the wait surfaces, and the
        //    fix is less GPU work (multisampling, target sizes, draw count). Restructuring the
        //    writes would move the stall, not remove it.
        //  * THE GPU IS KEEPING UP and the block is the staging path - a write aimed at a
        //    buffer the GPU still has in flight, or an exhausted staging ring
        //    [[vitaslop-mapped-at-creation-exhausts-a-staging-arena]]. Then N-buffering the
        //    per-pass arenas fixes it and touching GPU work would be wasted.
        //
        // This times SUBMIT -> "the GPU finished everything submitted". It is one promise per
        // present, resolved off the critical path: the value it stores is read by the NEXT
        // panel, so nothing here waits on it. A figure near the frame budget means saturated;
        // a small one means the GPU is idle and the stall is ours.
        {
            let pending = self.gpu_done_pending.clone();
            // Do not stack promises: if the previous one has not resolved, this frame is
            // already inside the window it is measuring and a second would only race it.
            // No clock, no measurement - and NOT an early return: this sits in the middle of
            // `present`, which owes its caller a `PresentOutcome`.
            // ATOMICS, not `Rc<Cell<_>>`: the callback must be `Send`.
            use std::sync::atomic::Ordering;
            if let (false, Some(started)) = (pending.load(Ordering::Relaxed), now_ms()) {
                pending.store(true, Ordering::Relaxed);
                let slot = self.gpu_done_us.clone();
                self.queue.on_submitted_work_done(move || {
                    if let Some(t) = now_ms() {
                        slot.store(((t - started) * 1000.0).max(0.0) as u64, Ordering::Relaxed);
                    }
                    pending.store(false, Ordering::Relaxed);
                });
            }
        }
        // The map is requested only now: before the submit it would resolve against an
        // unwritten buffer and describe zeros. See `PresentProbe::begin_map`.
        if let Some(probe) = self.probe.as_mut() {
            probe.begin_map();
        }
        self.pixel_tap.begin_map();
        if let Some(tp) = self.targets.as_mut() {
            tp.begin_map();
        }
        self.writeback.begin_map();
        // Deliver any map callback that is ready.
        //
        // On the device the probe announced itself and then produced NOTHING, on two runs -
        // the buffer was mapped and the callback never arrived. wgpu queues map callbacks
        // internally and delivers them from `poll`; native calls it with a blocking wait,
        // which a browser cannot do, so nothing was draining the queue at all. `Poll` is
        // non-blocking and is a no-op when there is nothing pending, so it is safe to call
        // every present rather than only when a probe is in flight.
        let _ = self.device.poll(wgpu::PollType::Poll);
        let ts_map = clock(&self.perf);
        self.queue.present(frame);
        let t3 = clock(&self.perf);
        self.present_span[3] += t2 - t_acq;
        self.present_span[4] += t3 - t2;
        self.split.sub_capture_ms += ts_cap - t2;
        self.split.sub_finish_ms += ts_fin - ts_cap;
        self.split.sub_submit_ms += ts_sub - ts_fin;
        self.split.sub_maps_ms += ts_map - ts_sub;
        self.split.sub_present_ms += t3 - ts_map;
        // `encode_chain` already splits itself over every pass of the frame - prepare (the
        // scene walk, which for a recompiled draw creates its bind groups), upload (the
        // arena writes) and pass (command encoding). Take that rather than reporting one
        // opaque encode number: the three have different fixes and only `pass` scales with
        // the wasm/JS boundary crossings per draw.
        let ph = self.gxm.chain_phases();
        // Per PRESENT, not per window: the worst frame is the one that needs explaining, and
        // the counters that explain it have to come from that same frame.
        let work = vitaslop_runtime::render::take_build_work();
        let enc_work = vitaslop_platform::gpu::take_encode_work();
        if t1 - t0 > self.split.worst_build_ms {
            self.split.worst_build_ms = t1 - t0;
            self.split.worst_pipe_wait_ms = pipe_wait;
            self.split.worst_draws = draws;
            self.split.worst_work = work;
        }
        self.split.pipe_wait_ms += pipe_wait;
        if t2 - t1 > self.split.worst_encode_ms {
            self.split.worst_encode_ms = t2 - t1;
            self.split.worst_encode_draws = draws;
            self.split.worst_enc_work = enc_work;
            self.split.worst_enc_phases = ph;
        }
        // >>> A SLOW ENCODE NAMES ITS OWN PHASES, on the present it happened. The window's
        // worst-encode line keeps only the last window's, and the lost-time list says only
        // `encode 7235` - a load's first present of a new world was exactly that, with 479
        // draws, and nothing said which half of `encode_chain` held it.
        if t2 - t_acq > 500.0 {
            logging::note(&format!(
                "[slow-encode] f{} {:.0} ms over {} scene(s) / {draws} draws: prepare {:.0} + upload {:.0} [arena {:.0}] + pass {:.0} + CHAIN {:.0} (precompile {:.0}, retire {:.0}, resident {:.0}; head {:.0}, scene-loop {:.0}, passes-wall {:.0}, tail {:.0}) | {}",
                guest_frame,
                t2 - t_acq,
                scenes.len(),
                ph.prepare_ms,
                ph.upload_ms,
                ph.arena_ms,
                ph.pass_ms,
                (t2 - t_acq - (ph.prepare_ms + ph.upload_ms + ph.pass_ms)).max(0.0),
                ph.precompile_ms,
                ph.retire_ms,
                ph.resident_ms,
                ph.chain_head_ms,
                ph.scene_loop_ms,
                ph.pass_wall_ms,
                ph.chain_tail_ms,
                enc_work.line(1),
            ));
        }
        self.split.work.add_pub(&work);
        self.split.enc_work.add(&enc_work);
        // Taken every present whether or not the knob is on: `take_prepare_split` is a handful
        // of relaxed swaps, and taking it here keeps the window's tally over exactly the
        // presents this window counted. Everything it holds is zero when the knob is off.
        self.split.prep.add(&vitaslop_platform::gpu::take_prepare_split());
        self.split.build_ms += t1 - t0;
        self.split.encode_ms += t2 - t1;
        self.split.prepare_ms += ph.prepare_ms;
        self.split.upload_ms += ph.upload_ms;
        self.split.arena_ms += ph.arena_ms;
        self.split.arena_create_ms += ph.arena_create_ms;
        self.split.arena_write_ms += ph.arena_write_ms;
        self.split.ubo_bg_ms += ph.ubo_bg_ms;
        self.split.precompile_ms += ph.precompile_ms;
        self.split.retire_ms += ph.retire_ms;
        self.split.resident_ms += ph.resident_ms;
        self.split.pass_ms += ph.pass_ms;
        self.split.chain_head_ms += ph.chain_head_ms;
        self.split.scene_loop_ms += ph.scene_loop_ms;
        self.split.pass_wall_ms += ph.pass_wall_ms;
        self.split.chain_tail_ms += ph.chain_tail_ms;
        self.split.negw_ms += ph.negw_ms;
        self.split.clip_measures += ph.clip_measures as u64;
        self.split.head_sweep_ms += ph.head_sweep_ms;
        self.split.head_scan_ms += ph.head_scan_ms;
        self.split.head_rtt_ms += ph.head_rtt_ms;
        self.split.gxp_draws += ph.gxp_draws as u64;
        self.split.fixed_draws += ph.fixed_draws as u64;
        self.split.submit_ms += t3 - t2;
        self.split.scenes += scenes.len() as u64;
        self.split.draws += draws as u64;
        self.split.presents += 1;
        // Collect a finished readback. The map callback lands on an event-loop turn after the
        // copy, so this is always a LATER frame than the one it describes - which is why the
        // description carries its own frame number.
        let bgra = self.probe_bgra;
        self.pixel_tap.deliver(bgra);
        if let Some(text) = self.probe.as_mut().and_then(|p| p.take_report(bgra)) {
            self.last_probe = Some(text);
        }
        // The offscreen targets go into the SAME panel section, under the surface, because the
        // two are one reading: the surface says the picture is wrong and the chain says where.
        if let Some(text) = self.targets.as_mut().and_then(|t| t.take_report(bgra)) {
            let mut s = self.last_probe.take().unwrap_or_default();
            s.push_str("CHAIN TARGETS, ");
            s.push_str(&text);
            self.last_probe = Some(s);
        }
        self.fps.tick();
        PresentOutcome::Presented
    }

    /// How many presents in a row may fail to acquire a surface texture before the run is
    /// declared over.
    ///
    /// Sized to be unmistakable rather than tight: a reconfigure takes effect on the next
    /// frame and a tab can be occluded for as long as the user looks elsewhere, so the bar is
    /// "this has not worked for several seconds of continuous attempts" - about four seconds
    /// at the pace this loop runs. Anything that recovers resets the counter to zero, so a
    /// healthy run can never reach it however long it plays.
    const ACQUIRE_FAILURE_LIMIT: u32 = 240;

    /// Say that the surface is occluded, once per occlusion rather than once per frame - the
    /// state lasts as long as the tab is in the background, and a line a frame would be the
    /// whole log.
    fn note_occluded(&mut self) {
        if !self.occluded {
            self.occluded = true;
            tracing::warn!(
                target: "vitaslop::gxm",
                "the surface is OCCLUDED (the page is not being composited): the emulator is \
                 still running the guest at full cost and nothing it renders is reaching the \
                 screen. This clears by itself when the page is visible again."
            );
        }
    }

    /// `Some(fatal)` once the surface has refused for [`Self::ACQUIRE_FAILURE_LIMIT`] presents
    /// in a row. Split out so both acquire arms escalate on exactly the same rule.
    fn acquire_gave_up(&self, last: &str) -> Option<PresentOutcome> {
        (self.acquire_failures >= Self::ACQUIRE_FAILURE_LIMIT).then(|| {
            PresentOutcome::Fatal(format!(
                "THE SURFACE HAS NOT PRODUCED A TEXTURE FOR {} PRESENTS IN A ROW (last answer: \
                 {last}), so nothing this run has rendered since then reached the screen. \
                 Continuing would keep the emulator at full cost against a black canvas, which \
                 is indistinguishable from a hang, so the run stops here.\n  {}",
                self.acquire_failures, self.surface_line
            ))
        })
    }

    /// The render split accumulated since the last read, and reset. Reported alongside the
    /// perf window so the two describe the same frames.
    fn take_split(&mut self) -> RenderSplit {
        core::mem::take(&mut self.split)
    }

    /// The surface description, for the diagnostics panel.
    /// How full the renderer's growing caches are - see `GxmRenderer::cache_sizes`.
    fn cache_sizes(&self) -> String {
        self.gxm.cache_sizes()
    }

    /// `(captured, delivered, skipped, dropped stale)` render-target writebacks - see
    /// [`RttWriteback`].
    fn writeback_counts(&self) -> (u64, u64, u64, u64) {
        self.writeback.counts()
    }

    fn writeback_unlanded(&self) -> usize {
        self.writeback.unlanded()
    }

    fn writeback_ages(&mut self) -> (f64, f64) {
        self.writeback.take_ages()
    }

    fn writeback_age_skips(&self) -> (f64, u64, String) {
        let why: Vec<String> = self
            .wb_age_why
            .iter()
            .map(|((a, w, h), (n, age, inf))| format!("{a:#010x} {w}x{h}: {n} (worst {age:.0} ms, {inf} in flight)"))
            .collect();
        (self.wb_max_age_ms, self.wb_age_skips_total, why.join(", "))
    }

    fn surface_line(&self) -> &str {
        &self.surface_line
    }

    /// The latest presented-surface description, if the probe produced one since the last
    /// window.
    /// `(declines, limit, arms, armed_now)` for the panel. See [`Self::stall_armed_for`] - the
    /// ARM count is the one that says whether the bound touched this run at all, and without it
    /// a reader cannot tell "the bound never engaged" from "the bound engaged and declined
    /// nothing". Cumulative, not windowed - see [`Self::backpressure_skips_total`].
    /// `(budget on, presents declined this run, newest measured GPU ms per frame, burn)` -
    /// see `gpu_budget`.
    fn gpu_budget_report(&self) -> (bool, u64, f64, u32, u64, String) {
        let ms = self.gxm.ts_latest().map_or(0.0, |(ms, _)| ms);
        let g = self.gpu_lag_seen;
        let seen = if g.0 == 0 {
            String::new()
        } else {
            format!(
                " LAG seen {} time(s), f{}..f{}: depth up to {}, measured GPU {:.1}-{:.1} ms/frame, oldest submit up to {:.0} ms of yielded time.",
                g.0, g.5, g.6, g.1, g.2, g.3, g.4
            )
        };
        (self.gpu_budget, self.gpu_budget_skips_total, ms, self.gpu_burn, self.gpu_lag_skips_total, seen)
    }

    fn backpressure_report(&self) -> (u64, u32, u64, bool) {
        (
            self.backpressure_skips_total,
            self.queue_depth_limit,
            self.stall_arms_total,
            self.stall_armed_for > 0,
        )
    }

    fn take_probe_report(&mut self) -> Option<String> {
        self.last_probe.take()
    }
}

/// Size of the EMULATOR's own wasm linear memory, in MB.
///
/// Not the guest's - that is a separate, fixed-size shared memory and never moves. This is
/// the Rust heap: everything the host allocates, which is what a leak on this side grows.
fn wasm_heap_mb() -> usize {
    // 64 KiB pages, so pages/16 is megabytes.
    core::arch::wasm32::memory_size(0) / 16
}

/// >>> TELL THE ENGINE HOW MUCH MEMORY THIS DEVICE HAS, from `navigator.deviceMemory`.
///
/// Every cache budget in this project was an absolute constant fitted on a desktop, adding up to
/// close to a gigabyte before the guest's own memory or the wasm heap - and the target device is
/// a phone whose owner has reported, repeatedly, that a long session makes the WHOLE device
/// sluggish. Nothing anywhere read a single property of the machine. This is the property the
/// browser already publishes, and the only one it publishes.
///
/// Best-effort by design: `deviceMemory` is absent on Firefox and Safari, and its own
/// specification caps it at 8, so a machine that does not answer and every desktop that does get
/// the budgets exactly as they are today. See [`vitaslop_platform::knobs::memory_scale`].
///
/// Called once at startup, before the first frame. It is not a knob - the engine that pays for
/// this runs whatever is defaulted [[vitaslop-pick-the-default-dont-add-a-knob]].
fn report_device_memory() {
    let Some(nav) = js_sys::global().dyn_ref::<web_sys::WorkerGlobalScope>().map(|g| g.navigator())
    else {
        return;
    };
    let Ok(v) = js_sys::Reflect::get(&nav, &JsValue::from_str("deviceMemory")) else {
        return;
    };
    let Some(gb) = v.as_f64() else {
        return;
    };
    vitaslop_platform::knobs::set_device_memory_gb(gb);
}

/// `performance.now()`, as a plain `fn` the renderer can hold.
///
/// `vitaslop-platform` cannot reach the browser clock itself (it has no `js-sys`, on purpose -
/// `vitaslop-runtime` depends on it for the neutral seam types), so its own phase Stopwatch
/// read 0.0 on wasm and the whole `prepare/upload/pass` split was structurally zero here. That
/// is what "the browser cannot split `encode`" really was: a statement about
/// `std::time::Instant`, not about the browser. This is installed with
/// `gpu::set_wasm_clock` and the split is measured on both engines from then on.
///
/// The `Performance` object is looked up ONCE and cached: it is a `Reflect::get` off the
/// global, and this is called four times per pass on a path that runs hundreds of times a
/// second.
fn perf_now() -> f64 {
    thread_local! {
        static P: Option<web_sys::Performance> = global_performance();
    }
    P.with(|p| p.as_ref().map(|p| p.now()).unwrap_or(0.0))
}

/// The `performance` clock from whichever global we run in - `window.performance` on
/// the main thread, `self.performance` in a Web Worker (which has no `window`).
fn global_performance() -> Option<web_sys::Performance> {
    js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("performance"))
        .ok()
        .and_then(|p| p.dyn_into::<web_sys::Performance>().ok())
}

/// Yield to the event loop for one frame tick, resolving asynchronously. On the main
/// thread this is `requestAnimationFrame` - it paces the live loop to the display
/// refresh (so presented FPS reflects real cadence) and keeps input listeners
/// responsive.
///
/// # >>> IN A WORKER IT IS A `MessageChannel`, BECAUSE `setTimeout(0)` IS CLAMPED TO 4 ms
/// A worker has no `requestAnimationFrame`, and the obvious fallback - `setTimeout(cb, 0)` -
/// is not zero. Every browser clamps a NESTED timeout (one scheduled from inside a timeout
/// callback, five deep) to a **4 ms minimum**, and this loop is an unbroken chain of exactly
/// that: the tick's continuation schedules the next tick. So the live loop paid ~4 ms of pure
/// waiting between every presented frame, on the engine that ships, and it was invisible in
/// every split - `cpu` measures the guest half and `render` the present, and this sits
/// between them where nothing was looking.
///
/// It matters more than its size suggests, because the race sits ON the vsync boundary: work
/// per present is ~17 ms against a 16.7 ms interval, so 4 ms decides whether a present lands
/// on one interval or two.
///
/// A `MessageChannel` message is a macrotask like a timeout - the event loop still turns, so
/// posted input and messages are serviced exactly as before - and it is not clamped. The
/// channel is built ONCE and reused: a fresh pair of ports per frame would trade the clamp
/// for an allocation.
///
/// >>> THE `window()` PROBE IS ASKED ONCE, AND THAT IS WORTH 20% OF THE WORKER THREAD.
/// `web_sys::window()` is an `instanceof Window` test on the global, and in a WORKER the
/// identifier `Window` does not exist at all - so the generated glue THROWS a `ReferenceError`
/// and catches it, on every call. That is ~20 us each with a deep JSPI stack live, and this
/// loop does not run once per frame: it spins on `next_tick` until wall time accrues, thousands
/// of times a second. MEASURED with a V8 sampling profile of the worker during a paced race:
/// `__wbg_instanceof_Window` was **17% of every sample on the thread**, the single largest
/// entry ahead of all guest code. Which global this is cannot change while the thread lives,
/// so it is one probe, cached.
///
/// It buys no frame rate on a machine that is already behind - a loop with no slack does not
/// spin - and that is not why it is here. A fifth of a core burnt continuously is heat on a
/// phone, contention with the GPU process, and battery, and thermal throttling is one of the
/// few things that can take a device from 60 to 30 in the middle of a race.
/// Wait until the next frame is DUE, rather than spinning until it is.
///
/// >>> THE SPIN WAS A TENTH OF THE WORKER THREAD, AND IT WAS WAITING.
/// [`next_tick`] is not called once per frame - the live loop calls it, checks the clock, finds
/// too little time has accrued to run a frame, and calls it again. A `MessageChannel` round
/// trip is ~20-50 us, so on a machine with slack (this desktop runs a race frame in ~10 ms of
/// a 16.7 ms budget) that is thousands of empty iterations a second. MEASURED with a V8
/// sampling profile of the worker during a paced race: `postMessage` 5.7% of all samples,
/// `JsFuture::from` + the per-tick closure another 3.3%, `set_onmessage` and `queueMicrotask`
/// most of the rest - **roughly a tenth of the thread, spent asking "is it time yet"**.
///
/// So when the next frame is more than a few milliseconds away, wait with ONE timeout instead.
/// The 4 ms nested-timeout clamp that made timeouts unusable for the tick itself is a FLOOR,
/// not a rounding: a `setTimeout(9)` waits about 9 ms. The last few milliseconds are still
/// approached on the channel, so the frame boundary keeps its old precision and a timer that
/// fires late is absorbed by the accumulator exactly as a late tick always was.
///
/// A machine that is BEHIND asks for zero and gets the old path unchanged - there is no slack
/// to sleep in, and that is the machine whose frame rate this must not touch. What it buys
/// there is on the phone: a tenth of a core not burnt is heat not made, and thermal throttling
/// is one of the few things that takes a device from 60 fps to 30 mid-race.
async fn next_tick_in(ms: f64) {
    // Below this, the channel is both cheaper and more precise than a timer.
    const MIN_SLEEP_MS: f64 = 5.0;
    // Wake this early and approach the boundary on the channel, so a coarse timer cannot
    // make a frame LATE - only slightly early, which costs one cheap tick.
    const SLACK_MS: f64 = 3.0;
    // >>> ONE EVENT-LOOP TURN PER TICK, AND THE REST OF THE WAIT COSTS NOTHING.
    //
    // Where `Atomics.wait` is available this is the whole function: sleep the wait out on it,
    // keep a millisecond back, and spend that millisecond on the ONE channel turn the tick owes
    // the event loop. That turn is not optional - a `VideoDecoder` answers on a TASK, and a
    // worker that never returns to its event loop starves the movie it is waiting for
    // ([[vitaslop-a-host-call-that-never-yields-starves-the-browser]]) - but ONE is enough, and
    // the loop was taking about fifteen.
    //
    // MEASURED before this, V8 profile of the worker during a race: `postMessage` 9.18% of all
    // samples, with `__wbindgen_cast` 3.37% + 2.05%, `_wbg_cb_unref` 1.56%, `queueMicrotask`
    // 1.30% and `set_onmessage` 0.77% behind it - roughly a sixth of the thread spent asking
    // "is it time yet". The timer path below is what a host without `Atomics.wait` gets.
    const YIELD_RESERVE_MS: f64 = 1.0;
    if ms > YIELD_RESERVE_MS {
        let deadline = now_ms().map(|t| t + ms);
        if precise_sleep(ms - YIELD_RESERVE_MS) {
            // The turn the event loop is owed, taken while there is still time in hand for it.
            next_tick().await;
            // Whatever the turn did not use. Landing ON the deadline matters: returning early
            // puts the caller straight back here with a sub-millisecond wait, which is the spin
            // this function exists to avoid.
            if let (Some(deadline), Some(now)) = (deadline, now_ms())
                && deadline > now {
                    precise_sleep(deadline - now);
                }
            return;
        }
    }
    if ms < MIN_SLEEP_MS {
        next_tick().await;
        return;
    }
    // >>> THE APPROACH THE DOC ABOVE PROMISES, WHICH THE CODE DID NOT MAKE.
    //
    // Sleeping `ms - SLACK` and returning leaves the wake-up wherever the host's timer put
    // it. A worker's timer is coarse - the 4 ms clamp is a FLOOR and the jitter above it is
    // the host's business - so the loop woke LATE, ran its one frame late, and presented
    // late, every tick. Under one-guest-frame-per-tick that is not a wobble that averages
    // out: the guest advances by exactly one frame whether the tick took 16.7 ms or 19.5,
    // so every millisecond of lateness is emulated time the run never gets back. A device
    // measured `period 19.5 ms` where the work was 10.2 - 86% speed out of a machine with
    // 40% headroom.
    //
    // So the timer only gets the loop CLOSE, and the last few milliseconds are walked on
    // the channel (~20-50 us a turn), which is what the comment above always claimed. The
    // spin that cost a tenth of the worker thread was the OUTER loop asking "is it time
    // yet" for the whole sleep; three or four turns at the end of one is not that.
    //
    // >>> AND THE SLACK IS LEARNED, BECAUSE A FIXED 3 ms IS A GUESS ABOUT A HOST.
    //
    // The walk repairs a timer that fires EARLY. It can do nothing about one that fires LATE,
    // and late is what a phone's worker does: Android Chrome coalesces and throttles timers in
    // a busy renderer, and a device measured 9.3 ms of sleep on ticks where this function was
    // asked for less than that - the walk cannot give back time already spent. So the timer's
    // own error is measured and subtracted from the next request. A host that returns on time
    // keeps a 3 ms slack and one channel turn; a host that runs 15 ms late is asked for 15 ms
    // less until it lands, and in the limit stops being asked at all and the wait becomes the
    // walk. It costs one f64 per thread and it needs no knob, because the number it wants is a
    // property of the host and cannot be known here.
    let deadline = now_ms().map(|t| t + ms);
    let delay = (ms - SLACK_MS - timer_overshoot_ms()).clamp(0.0, 1000.0);
    // Below the host's own timer floor there is nothing to ask for: a worker clamps a nested
    // `setTimeout` to about 4 ms, so a 1 ms request comes back in 4 and the measurement below
    // would read that as the host running 3 ms late - a correction that feeds itself. Walk
    // instead, which is what the remaining time is short enough for anyway.
    const MIN_TIMER_MS: f64 = 4.0;
    if delay < MIN_TIMER_MS {
        let Some(deadline) = deadline else { return };
        let mut turns = 0u32;
        while turns < MAX_APPROACH_TURNS {
            let Some(left) = now_ms().map(|t| deadline - t).filter(|&l| l > 0.0) else { return };
            if precise_sleep(left) {
                return;
            }
            turns += 1;
            next_tick().await;
        }
        return;
    }
    let asked_at = now_ms();
    let promise = js_sys::Promise::new(&mut |resolve, _reject| {
        let cb = Closure::once_into_js(move |_: JsValue| {
            let _ = resolve.call0(&JsValue::UNDEFINED);
        });
        let set_timeout = js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("setTimeout"))
            .ok()
            .and_then(|f| f.dyn_into::<js_sys::Function>().ok());
        match set_timeout {
            Some(f) => {
                let _ = f.call2(
                    &JsValue::UNDEFINED,
                    cb.as_ref().unchecked_ref(),
                    &JsValue::from_f64(delay),
                );
            }
            // No `setTimeout` at all is not a thing any host does, but resolving immediately
            // degrades to the old spin rather than hanging the run.
            None => {
                let _ = js_sys::Function::from(cb).call0(&JsValue::UNDEFINED);
            }
        }
    });
    let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
    if let (Some(t0), Some(t1)) = (asked_at, now_ms()) {
        note_timer_overshoot(t1 - t0 - delay);
    }
    // Walk the rest of the way, on the CHEAPEST wait this thread has - see `precise_sleep`.
    let Some(deadline) = deadline else { return };
    let mut turns = 0u32;
    while turns < MAX_APPROACH_TURNS {
        let Some(left) = now_ms().map(|t| deadline - t).filter(|&l| l > 0.0) else { break };
        if precise_sleep(left) {
            break;
        }
        turns += 1;
        next_tick().await;
    }
}

/// Block this thread for `ms` on `Atomics.wait`, returning whether it did.
///
/// >>> THE TICK'S OWN WAIT WAS A TENTH OF THE WORKER THREAD.
///
/// MEASURED with a V8 profile of the worker during a race: `postMessage` **9.18%** of all
/// samples, plus `__wbindgen_cast` 3.37% + 2.05%, `_wbg_cb_unref` 1.56%, `queueMicrotask`
/// 1.30% and `set_onmessage` 0.77% - the closure churn around it. Every one of those is the
/// `MessageChannel` round trip this loop uses to wait, and it uses it because a worker's timer
/// is clamped to 4 ms and the last few milliseconds of a frame have to come from somewhere.
///
/// A worker has a better primitive. `Atomics.wait` blocks the thread for a precise duration
/// with no task, no closure and no allocation - it is the one wait in the platform that costs
/// nothing to take. It is forbidden on the main thread, which is why this is guarded and falls
/// back to the channel: the same live loop runs there in the non-worker mode.
///
/// What it gives up is the event loop for the duration, which is exactly what a loop with
/// nothing to do wants to give up. The audio ring is serviced by the worklet on its own thread
/// out of the same `SharedArrayBuffer`, so a sleep here is not a gap in the sound.
fn precise_sleep(ms: f64) -> bool {
    if ms <= 0.0 {
        return true;
    }
    thread_local! {
        /// A one-word shared array to wait on. Its value is never changed, so the wait always
        /// runs to its timeout - this is a sleep, not a handshake. `None` where
        /// `SharedArrayBuffer` or `Atomics.wait` is unavailable (the main thread, or a page
        /// that is not cross-origin isolated).
        static SLEEPER: Option<js_sys::Int32Array> = {
            let ok = js_sys::global()
                .dyn_ref::<web_sys::DedicatedWorkerGlobalScope>()
                .is_some();
            ok.then(|| js_sys::Int32Array::new(&js_sys::SharedArrayBuffer::new(4).into()))
                .filter(|a| js_sys::Atomics::wait_with_timeout(a, 0, 1, 0.0).is_ok())
        };
    }
    // `Atomics.wait` sleeps only while the stored word EQUALS the value asked for, and returns
    // "not-equal" immediately otherwise. The word is zero and stays zero, so asking for 0 is
    // what makes this a sleep - and asking for 1, as the capability probe above does, is what
    // makes that probe return at once instead of blocking for its timeout.
    SLEEPER.with(|s| match s {
        Some(a) => js_sys::Atomics::wait_with_timeout(a, 0, 0, ms).is_ok(),
        None => false,
    })
}

/// How many channel turns `next_tick_in` will spend walking up to a deadline before it gives
/// up and returns late anyway. A turn is tens of microseconds and the timer lands within a
/// few milliseconds of its target, so the loop below normally runs a handful of times; the
/// bound exists so a host whose clock or channel misbehaves cannot turn pacing into a spin.
const MAX_APPROACH_TURNS: u32 = 200;

thread_local! {
    /// How late this host's timer has been running, in milliseconds - an EMA of
    /// `(actual - requested)` over the sleeps [`next_tick_in`] has taken. Subtracted from the
    /// next request so the wake-up lands on the frame boundary instead of past it.
    static TIMER_OVERSHOOT_MS: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };

    /// `(our translation, module compile, pipeline create, compiled ahead of any draw)` in
    /// milliseconds, accumulated over the whole run for the `SHADER BUILDS` diagnostic.
    ///
    /// Kept here rather than read straight from the platform counters because those counters
    /// RESET when taken: the panel is rendered per window, and a window that built no shader
    /// would otherwise report zero and erase a burst that a earlier window paid.
    static SHADER_BUILD_MS: RefCell<(f64, f64, f64, f64)> =
        const { RefCell::new((0.0, 0.0, 0.0, 0.0)) };
}

/// The learned timer error, never negative: a host whose timer returns EARLY is already handled
/// by the channel walk, and asking it for MORE than the wait would make the loop late on
/// purpose.
fn timer_overshoot_ms() -> f64 {
    TIMER_OVERSHOOT_MS.with(|c| c.get())
}

/// Fold one sleep's error into the estimate.
///
/// Rises fast and falls slow (1/4 up, 1/32 down). Being late costs emulated time every tick it
/// happens, and being early costs one channel turn - so the estimate should chase a host that
/// starts running late and let go of it reluctantly. Clamped to a frame: an outlier from a
/// hitch or a backgrounded tab must not make the next sleep zero for the rest of the run.
fn note_timer_overshoot(error_ms: f64) {
    TIMER_OVERSHOOT_MS.with(|c| {
        let prev = c.get();
        let next = if error_ms > prev {
            prev + (error_ms - prev) * 0.25
        } else {
            prev + (error_ms - prev) / 32.0
        };
        c.set(next.clamp(0.0, 1000.0 / 60.0));
    });
}

/// `performance.now()` from whatever global this thread has, or `None` if there is none.
///
/// The live loop holds a `Performance` already; this is for the free functions that do not,
/// and it is looked up once per thread rather than per call.
fn now_ms() -> Option<f64> {
    thread_local! {
        static PERF: Option<web_sys::Performance> = js_sys::Reflect::get(
            &js_sys::global(),
            &JsValue::from_str("performance"),
        )
        .ok()
        .and_then(|p| p.dyn_into::<web_sys::Performance>().ok());
    }
    PERF.with(|p| p.as_ref().map(|p| p.now()))
}

async fn next_tick() {
    // `None` = this thread has no `window` (a worker), which is the case the loop actually
    // runs in. Asked once per thread and remembered.
    thread_local! {
        static WINDOW: Option<web_sys::Window> = web_sys::window();
    }
    let promise = js_sys::Promise::new(&mut |resolve, _reject| {
        let cb = Closure::once_into_js(move |_t: JsValue| {
            let _ = resolve.call0(&JsValue::UNDEFINED);
        });
        if WINDOW.with(|w| {
            w.as_ref().map(|window| {
                let _ = window.request_animation_frame(cb.as_ref().unchecked_ref());
            })
        }).is_some() {
            return;
        }
        thread_local! {
            static CHANNEL: Option<web_sys::MessageChannel> = web_sys::MessageChannel::new().ok();
        }
        let posted = CHANNEL.with(|ch| {
            let Some(ch) = ch else { return false };
            // The resolver rides ON the message, so the port needs no per-call handler
            // registration: `port1.onmessage` is set here each time (a property write, not an
            // allocation) and fires once for the message posted immediately after.
            let f: js_sys::Function = cb.as_ref().unchecked_ref::<js_sys::Function>().clone();
            ch.port1().set_onmessage(Some(&f));
            ch.port2().post_message(&JsValue::NULL).is_ok()
        });
        if posted {
            return;
        }
        // No `MessageChannel` (or it refused): the clamped timeout is still correct, just
        // slower, so it stays as the fallback rather than the run stopping.
        let set_timeout = js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("setTimeout"))
            .ok()
            .and_then(|f| f.dyn_into::<js_sys::Function>().ok());
        if let Some(set_timeout) = set_timeout {
            let _ = set_timeout.call2(
                &JsValue::UNDEFINED,
                cb.as_ref().unchecked_ref(),
                &JsValue::from_f64(0.0),
            );
        }
    });
    let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
}

/// Per-frame scheduler round cap for the live loop. Steady frames retire far fewer
/// resumes than this, but the FIRST frame runs the entire boot (every `module_init`
/// then the eboot entry) up to the first display flip, which is millions of resumes -
/// so the cap is generous. It only backstops a livelocked frame so it terminates
/// rather than hanging the tab forever.
const PER_FRAME_ROUNDS: u64 = 60_000_000;

/// How much of the title's debug console the end-of-run report carries - enough for the last
/// screenful of a log, small enough not to bury the rest of the diagnostics.
const GUEST_CONSOLE_TAIL: usize = 2048;

/// The heavy one-time setup shared by the main-thread and worker live paths: build the
/// guest filesystem from the fetched container bytes, decrypt + link + transpile the
/// title, and stand up the preemptive scheduler over a [`BrowserWorld`]. Returns the
/// ready scheduler plus the numbers for the setup status line. `live` is the shared
/// input cell the world reads (fed by DOM listeners on the main thread, or by the page's
/// forwarded events in the worker).
struct GameSetup {
    sched: browser_sched::BrowserSched,
    nfiles: usize,
    n_modules: usize,
    image_kib: usize,
    decrypt_ms: f64,
    transpile_ms: f64,
    /// How many of the title's function imports have no handler - each one stops the run if
    /// called. A count in the setup line; the list itself is in the report of the one that does.
    unhandled_imports: usize,
}

impl GameSetup {
    /// The one-line setup status, tagged with where the run lives (main thread / worker).
    fn status(&self, home: &str) -> String {
        format!(
            "retail title live in browser ({home}): {} files, {} modules, image {} KiB | decrypt/link {:.0} ms + transpile {:.0} ms (one-time) | {} imported function(s) unhandled | rendering live via WebGPU",
            self.nfiles,
            self.n_modules,
            self.image_kib,
            self.decrypt_ms,
            self.transpile_ms,
            self.unhandled_imports,
        )
    }
}

/// Where this run's title comes from. The page says which explicitly - an unrecognised
/// `kind` is an error rather than a guess, because the two differ in how much memory the
/// run needs and a silent fallback to the wrong one is exactly the failure this seam
/// exists to prevent.
enum Source {
    /// Bytes handed straight over from JS. Fine for a small fixture, and the reason a
    /// retail title could not boot: see [`Source::Opfs`].
    Memory(js_sys::Object),
    /// The title stored in OPFS, read in pieces. The product path.
    Opfs(opfs::OpfsReader),
}

impl Source {
    fn from_js(v: JsValue) -> Result<Self, JsValue> {
        let obj: js_sys::Object = v.dyn_into()?;
        let kind = js_sys::Reflect::get(&obj, &JsValue::from_str("kind"))?
            .as_string()
            .unwrap_or_default();
        let payload = js_sys::Reflect::get(&obj, &JsValue::from_str("payload"))?;
        match kind.as_str() {
            "opfs" => Ok(Source::Opfs(opfs::OpfsReader::new(payload)?)),
            "memory" => Ok(Source::Memory(payload.dyn_into()?)),
            other => Err(JsValue::from_str(&format!(
                "game source kind {other:?} is not one of \"opfs\" / \"memory\""
            ))),
        }
    }
}

/// A guest module built elsewhere, plus the two layout numbers the scheduler needs from
/// the transpile that produced it. Small enough to cross a `postMessage` alongside the
/// module itself.
struct Prebuilt {
    module: js_sys::WebAssembly::Module,
    mem_pages: u32,
    mirror_off: Option<u64>,
    dirty_off: Option<u64>,
    /// Guest address of each transpiled function, in wasm function order.
    ///
    /// # Why this has to cross the worker boundary
    /// The production path transpiles in a THROWAWAY worker and hands the run worker a
    /// compiled module. The run worker therefore never sees the artifact - so it never
    /// learns which guest function each wasm index is, and a guest fault's backtrace comes
    /// back as bare module indices that nobody holding a phone can resolve. MEASURED: the
    /// first device capture after the fatal box was wired showed ten frames of
    /// `wasm-function[5362]` and nothing else, because the table was recorded in the worker
    /// that had already been thrown away.
    ///
    /// It is ~88 KB for a retail title (one u32 per function), transferred once at setup.
    func_addrs: Vec<u32>,
    /// The guest region offset the module was emitted for (`Program::host_off`); 0 for a
    /// memory of its own. The run worker refuses a module built for another offset.
    host_off: u32,
    /// Layout offset of the runtime entry table, for code found at run time - see
    /// `vitaslop_runtime::runtime_code`. `None` from a worker that did not send it, which
    /// leaves a dispatch miss the loud trap it was.
    runtime_off: Option<u64>,
}

impl Prebuilt {
    /// Read the `{ module, memPages, mirrorOff }` a transpile worker posted back. Every
    /// field is required: a missing one would mean running a module against the wrong
    /// memory layout, which corrupts the guest rather than failing.
    fn from_js(v: &JsValue) -> Result<Option<Self>, JsValue> {
        if v.is_undefined() || v.is_null() {
            return Ok(None);
        }
        let get = |k: &str| js_sys::Reflect::get(v, &JsValue::from_str(k));
        let module = get("module")?
            .dyn_into::<js_sys::WebAssembly::Module>()
            .map_err(|_| JsValue::from_str("prebuilt.module is not a WebAssembly.Module"))?;
        let mem_pages = get("memPages")?
            .as_f64()
            .ok_or_else(|| JsValue::from_str("prebuilt.memPages missing"))? as u32;
        let mirror = get("mirrorOff")?;
        let mirror_off = if mirror.is_null() || mirror.is_undefined() {
            None
        } else {
            Some(mirror.as_f64().ok_or_else(|| JsValue::from_str("bad prebuilt.mirrorOff"))? as u64)
        };
        // The guest-store dirty map. Absent is a legitimate answer here (a module built
        // without tracking has none), so unlike the two above it is not an error - what
        // would be an error is treating a missing map as "nothing was written", which is
        // why it travels as an Option all the way to `GuestMemory::dirty_since`.
        let dirty = get("dirtyOff")?;
        let dirty_off = if dirty.is_null() || dirty.is_undefined() {
            None
        } else {
            Some(dirty.as_f64().ok_or_else(|| JsValue::from_str("bad prebuilt.dirtyOff"))? as u64)
        };
        // Absent is tolerated: an older transpile worker did not send it, and a backtrace
        // with unnamed frames is worse than one with names but not worth failing the run.
        let func_addrs = match get("funcAddrs")? {
            v if v.is_undefined() || v.is_null() => Vec::new(),
            v => js_sys::Uint32Array::new(&v).to_vec(),
        };
        // Required: a module built for a host region run against a separate memory (or
        // the reverse) reads the wrong bytes from its first instruction.
        let host_off = get("hostOff")?
            .as_f64()
            .ok_or_else(|| JsValue::from_str("prebuilt.hostOff missing"))? as u32;
        let runtime_off = get("runtimeOff")?.as_f64().map(|v| v as u64);
        Ok(Some(Prebuilt { module, mem_pages, mirror_off, dirty_off, func_addrs, host_off, runtime_off }))
    }
}

/// What a transpile produced, without the artifact's other baggage.
struct Transpiled {
    wasm: Vec<u8>,
    mem_pages: u32,
    mirror_off: Option<u64>,
    dirty_off: Option<u64>,
    /// Layout offset of the runtime entry table - see `vitaslop_runtime::runtime_code`.
    runtime_off: u64,
    ms: f64,
    /// Guest address of each transpiled function - see [`Prebuilt::func_addrs`].
    func_addrs: Vec<u32>,
}

/// Transpile `linked` in THIS worker. Costs ~463 MB of heap that can never be given back
/// (see the note at the call site), so the production path builds it elsewhere.
/// Whether this bundle's linear memory is a SHARED one - the wasm-threads build
/// (`build.mjs`), which `VITASLOP_SMP` needs and the single-worker run tolerates.
pub(crate) fn host_memory_is_shared() -> bool {
    wasm_bindgen::memory()
        .dyn_into::<js_sys::WebAssembly::Memory>()
        .map(|m| m.buffer().is_instance_of::<js_sys::SharedArrayBuffer>())
        .unwrap_or(false)
}

/// Set every emit setting this worker's transpile will run under, from the knobs. Split out of
/// [`transpile_here`] so the transpile cache key ([`transpile_key`]) is taken over exactly the
/// settings the transpile would use - see `vitaslop_transpiler::codegen_fingerprint`.
fn configure_transpiler() {
    // Ask the transpiler for software fuel BEFORE it emits. The browser's WebAssembly
    // engine has no fuel counter of its own, so without this a guest loop that makes no
    // host call runs forever and takes the tab with it - see `browser_sched::preempt_note`.
    // Native does not do this: wasmtime interrupts a thread on real fuel, so its module
    // stays free of the counter entirely.
    vitaslop_transpiler::set_fuel_interval(browser_sched::fuel_interval());
    // The module imports THIS bundle's own memory, so it has to declare it exactly as it is:
    // `shared` (with a maximum) in the wasm-threads bundle, plain otherwise. Read off the
    // memory itself, so the bundle and the module cannot disagree.
    vitaslop_transpiler::set_shared_host_memory(host_memory_is_shared());
    // `VITASLOP_SMP=1`: emit for guest threads running at ONCE on several workers - see
    // `smp.rs`. Off (the default) the module is byte-for-byte the one-worker build.
    vitaslop_transpiler::set_smp(smp::enabled());
    // And NOT to export every translated function: V8 builds a JS wrapper for each export of
    // each instance, and one instance per guest thread times ~43,000 exports exhausted the
    // renderer's pointer tables. Entries go through the dispatcher instead - see
    // `vitaslop_transpiler::emit::set_function_exports`.
    vitaslop_transpiler::set_function_exports(false);
    // And ask it to stamp guest STORES, which lets the capture prove a texture is
    // unchanged without comparing its bytes (`TextureSnapshots`) - 40% of a race frame
    // on the desktop, and about half the browser's guest CPU. Emitted unbilled, so the
    // game clock cannot tell the difference. Native does not do this either: wasmtime
    // bills every operator it executes, so the stamps would speed its clock up.
    vitaslop_transpiler::set_dirty_tracking(true);
    // And whether a run of stores off one base register shares ONE mark. This is the
    // engine that has to answer it - the coalescer removes operators and adds none, so the
    // clock and the expansion factor cannot see it, and V8 wall-clock on matched frames is
    // the only instrument that can. VALUE-sensitive (`=0` is the OFF arm), like
    // `VITASLOP_DIRTY_PAGES` and for the same reason.
    vitaslop_transpiler::set_dirty_run_marks(!matches!(
        vitaslop_runtime::knobs::var("VITASLOP_DIRTY_RUN_MARK").as_deref(),
        Ok("0")
    ));
    // And whether an SMP build's mark stores only when the byte differs (the false-sharing
    // fix, `emit::dirty_mark_tested`). `=0` is the arm back to the unconditional store.
    vitaslop_transpiler::set_dirty_mark_tested(!matches!(
        vitaslop_runtime::knobs::var("VITASLOP_DIRTY_MARK_TEST").as_deref(),
        Ok("0")
    ));
    // And the two control-flow forms code found at run time leans on: guest tail jumps as
    // `return_call`, and following a return that does not land on its caller. Both on by
    // default; `=0` is each one's arm back. Routed because a browser has no environment.
    vitaslop_transpiler::set_tail_calls(!matches!(
        vitaslop_runtime::knobs::var("VITASLOP_TAIL_CALLS").as_deref(),
        Ok("0")
    ));
    vitaslop_transpiler::set_nonlocal_returns(!matches!(
        vitaslop_runtime::knobs::var("VITASLOP_NONLOCAL_RETURNS").as_deref(),
        Ok("0")
    ));
    // Hand the engine-agnostic runtime this engine's clock, so its per-phase timers work
    // HERE. They are `#[cfg]`-inert on wasm without one - there is no `Instant` - which is
    // why a browser frame could only ever report one undifferentiated number while the
    // desktop profiler split the same code into eight phases. Gated on `VITASLOP_PERF`
    // inside `perf`, so an ordinary run still pays nothing.
    vitaslop_runtime::perf::set_clock(browser_sched::perf_clock);
    vitaslop_runtime::host::set_host_wall_clock(smp::abs_ms);
    // And whether to hold the ARM register file in wasm LOCALS along each straight-line
    // run instead of on its globals (`transpiler::promote`). Routed through the override
    // table rather than read from the environment because THIS is the engine that has to
    // answer the question: promotion adds operators and removes none, so fuel and the
    // expansion factor cannot see it, and V8 wall-clock on matched frames is the only
    // instrument that can.
    //
    // `knobs::flag` honours `=0` as OFF - it did not always, and that cost a measurement:
    // an A/B whose OFF arm was written `VITASLOP_PROMOTE_REGS=0` ran the PROMOTED build in
    // both arms and reported a clean, meaningless "no difference". See `knobs::flag`.
    vitaslop_transpiler::set_promote_registers(
        vitaslop_runtime::knobs::flag("VITASLOP_PROMOTE_REGS"),
    );
    // And which carry/overflow forms `emit_flags_add` uses. Routed the same way and for the
    // same reason: `flags-add` was 39% of every operator the transpiler emitted, the new
    // closed forms cut the module 5.3% and executed operators 8.7%, and THREE interleaved
    // desktop repeats put the wall-clock difference inside the noise. V8 on a phone is the
    // engine the answer belongs to. `=1` selects the OLD 64-bit carry.
    vitaslop_transpiler::set_flags_wide_c(vitaslop_runtime::knobs::flag("VITASLOP_FLAGS_WIDE_C"));
    // And whether every FALLTHROUGH is routed through the function's `br_table` dispatch
    // loop as well. This one is an ABLATION - it can only make the module slower - and it is
    // here because it is the only way to price what a structured-control-flow emitter (a
    // relooper) would be worth. The module carries one indirect branch per 10.5 guest
    // instructions; whether that is 2% of a browser frame or 25% decides whether the
    // relooper is the next big piece of work or a refuted idea, and neither the operator
    // count nor the fuel figure can tell the difference.
    vitaslop_transpiler::set_dispatch_all(vitaslop_runtime::knobs::flag("VITASLOP_DISPATCH_ALL"));
    // And whether the module carries the guest-address name section. Browser-reachable for
    // the profiler's sake: a V8 CPU profile of the worker is the only instrument that can rank
    // the inside of a frame without taxing what it measures, and without this section every
    // guest function in it is a bare `wasm-function[N]`.
    vitaslop_transpiler::set_wasm_names(vitaslop_runtime::knobs::flag("VITASLOP_WASM_NAMES"));
    // And the per-block execution tracer's ranges. Emitted at transpile time, so this worker
    // is the only place it can be asked for - and a browser-only divergence from a desktop
    // that works is exactly the question it answers.
    // The emit-time diagnostic family, forwarded verbatim so a knob is spelled the same way
    // here as in a desktop run script.
    for name in vitaslop_transpiler::EMIT_KNOBS_OVERRIDABLE {
        if let Ok(v) = vitaslop_runtime::knobs::var(name) {
            tracing::warn!("{name}={v:?} - emit-time diagnostic armed for this transpile");
            vitaslop_transpiler::set_emit_knob(name, &v);
        }
    }
    if vitaslop_runtime::knobs::flag("VITASLOP_TRACK_PC") {
        vitaslop_transpiler::set_track_pc(true);
    }
    // `VITASLOP_GUEST_PROF=<from frame>:<frames>`: the on-device guest-function sampler (see
    // `smp::guest_prof`) - the module marks which guest function each worker is executing.
    if smp::guest_prof().is_some() {
        vitaslop_transpiler::set_guest_prof(true);
    }
    if let Ok(spec) = vitaslop_runtime::knobs::var("VITASLOP_TRACE_BLOCKS") {
        let ranges = vitaslop_transpiler::parse_trace_blocks(&spec);
        tracing::warn!(
            "VITASLOP_TRACE_BLOCKS: tracing {} guest block range(s) - every block entry in them calls the svc hook",
            ranges.len()
        );
        vitaslop_transpiler::set_trace_blocks(ranges);
    }
}

fn transpile_here(
    linked: &vitaslop_runtime::link::LinkedProgram,
    perf: &web_sys::Performance,
    host_off: u32,
) -> Result<Transpiled, JsValue> {
    configure_transpiler();
    let t = perf.now();
    let built = vitaslop_transpiler::transpile_lenient(&linked.shared_program_at(host_off));
    let ms = perf.now() - t;
    // >>> THE EXPANSION FACTOR IS REPORTED, because the emulated CPU's SPEED depends on
    // it. The game clock is charged per unit of fuel and a unit of fuel is one executed
    // wasm operator, so the console runs at `fuel rate / operators-per-guest-instruction`.
    // Improve this transpiler's codegen and the emulated Vita silently gets faster unless
    // the calibration moves with it - a faithfulness change with nothing to notice it by.
    // Printing it is what turns that into something a capture can be read against.
    let x = built.artifact.expansion;
    logging::note(&format!(
        "[setup] transpiled wasm {} MB, {} functions (the per-instance funcref table), \
         guest memory {} MB, emulator heap {} MB | code expansion {:.2} wasm operators \
         per guest instruction ({} instructions -> {} operators)",
        built.artifact.wasm.len() / (1024 * 1024),
        built.artifact.funcs.len(),
        linked.mem_bytes / (1024 * 1024),
        wasm_heap_mb(),
        x.per_instruction(),
        x.arm_instructions,
        x.emitted_ops,
    ));
    // >>> AND WHICH BUILD THIS IS, so an A/B can never again be a build measured against
    // itself. The register file is either on its globals or in locals, and the two are
    // indistinguishable from every other counter a run reports - the expansion factor
    // moves (9.87 -> 10.33 on one title) but nothing SAYS which arm produced it.
    logging::note(&format!(
        "[setup] register promotion {} | {} accesses would become LOCAL ({:.1}% of all \
         operators), {} left on their globals, {} operators of overhead",
        if vitaslop_transpiler::promote_registers() { "ON" } else { "OFF" },
        x.promotion.converted,
        x.promotion.converted_share(x.emitted_ops),
        x.promotion.left,
        x.promotion.overhead,
    ));
    let func_addrs: Vec<u32> = built.artifact.funcs.iter().map(|f| f.addr).collect();
    // Record it for THIS worker too: the main-thread path transpiles in place and runs the
    // guest itself, so it needs the table without any handoff.
    browser_sched::record_function_addresses(func_addrs.clone());
    Ok(Transpiled {
        wasm: built.artifact.wasm,
        mem_pages: built.artifact.mem_pages,
        mirror_off: built.artifact.mirror_off,
        dirty_off: built.artifact.dirty_off,
        runtime_off: built.artifact.runtime_off,
        ms,
        func_addrs,
    })
}

/// The record of code found at run time for this run (see `vitaslop_runtime::runtime_code`),
/// made against the program the module was transpiled from, under this worker's transpile
/// settings - the ones `configure_transpiler` selects, which named the module in the transpile
/// cache - so a side module agrees with its main module about every offset.
///
/// `None`, and a dispatch miss the loud trap it was, when the module came without its entry
/// table's offset, or when the guest has a memory of its own: the table is written from here,
/// through this worker's memory, which is then not the guest's.
fn runtime_code(
    linked: &vitaslop_runtime::link::LinkedProgram,
    host_off: u32,
    func_addrs: Vec<u32>,
    runtime_off: Option<u64>,
) -> Option<std::sync::Arc<vitaslop_runtime::runtime_code::RuntimeCode>> {
    let runtime_off = runtime_off?;
    if host_off == 0 || func_addrs.is_empty() {
        return None;
    }
    configure_transpiler();
    Some(std::sync::Arc::new(vitaslop_runtime::runtime_code::RuntimeCode::new(
        linked.shared_program_at(host_off).to_owned(),
        func_addrs,
        vitaslop_transpiler::EmitSettings::capture(),
        runtime_off,
    )))
}

/// Bytes reserved for the guest region inside the emulator's memory: the guest's own
/// address space plus room for what the transpiler lays out above it (the dispatch table,
/// the mirror block, the dirty map, the diagnostics word). The layout's real size is
/// checked against this when the engine is built.
const GUEST_REGION_BYTES: usize = vitaslop_runtime::link::GUEST_MEM_BYTES as usize + 4 * 1024 * 1024;

/// >>> RESERVE THE GUEST REGION IN THIS WORKER'S MEMORY and return its offset - the page
/// calls it on the run worker before transpiling, and the transpile worker builds the
/// module for that offset. See `browser_sched::HostRegion` for why the guest lives here.
/// Returns 0 under `VITASLOP_BROWSER_SPLIT_MEMORY=1`, which keeps the separate,
/// exactly-sized guest memory of before (a guest pointer past its region then TRAPS
/// instead of reaching the emulator's heap - the diagnostic arm for a wild pointer).
#[wasm_bindgen]
pub fn reserve_guest_region() -> Result<u32, JsValue> {
    if matches!(vitaslop_runtime::knobs::var("VITASLOP_BROWSER_SPLIT_MEMORY").as_deref(), Ok("1")) {
        return Ok(0);
    }
    browser_sched::reserve_guest_region(GUEST_REGION_BYTES)
}

/// Mount the title, link it, and transpile+compile the guest module - and NOTHING else.
///
/// Runs in a throwaway worker whose whole point is to be terminated afterwards: the
/// transpile's ~463 MB peak cannot be returned to the system by a wasm heap, so the only
/// way to stop paying for it is for the heap it happened in to cease to exist. Returns
/// `{ module, memPages, mirrorOff }` for [`run_game_worker`] to run against.
#[wasm_bindgen]
pub async fn transpile_title(source: JsValue, host_off: u32) -> Result<JsValue, JsValue> {
    crate::logging::install_panic_hook();
    logging::init();
    let perf = global_performance().ok_or_else(|| JsValue::from_str("no performance clock"))?;
    let t_mount = perf.now();
    let Mounted { linked, launcher, .. } = mount_and_link(source).await?;
    let t_link = perf.now();
    // `host_off` is the RUN worker's reservation (`reserve_guest_region`), which this
    // throwaway worker never sees itself: the module is emitted for where the guest will
    // live, not where this worker could put it.
    let built = transpile_here(&linked, &perf, host_off)?;
    let t_trans = perf.now();
    let module = browser_sched::compile_module(&built.wasm).await?;
    let t_comp = perf.now();
    let out = js_sys::Object::new();
    // >>> WHERE THE PER-PLAY PREPARE GOES: mount + link (OPFS, ELF), OUR ARM -> wasm transpile,
    // and the BROWSER compiling that wasm. Three costs with three unrelated remedies.
    js_sys::Reflect::set(
        &out,
        &JsValue::from_str("split"),
        &JsValue::from_str(&format!(
            "mount+link {:.0} ms, transpile {:.0} ms, browser wasm compile {:.0} ms, wasm {} KB",
            t_link - t_mount,
            t_trans - t_link,
            t_comp - t_trans,
            built.wasm.len() / 1024
        )),
    )?;
    js_sys::Reflect::set(&out, &JsValue::from_str("module"), &module)?;
    js_sys::Reflect::set(&out, &JsValue::from_str("hostOff"), &JsValue::from_f64(host_off as f64))?;
    js_sys::Reflect::set(&out, &JsValue::from_str("memPages"), &JsValue::from_f64(built.mem_pages as f64))?;
    // The wasm-index -> guest-address table, so the RUN worker can name guest functions in
    // a fault backtrace. See `Prebuilt::func_addrs`.
    js_sys::Reflect::set(
        &out,
        &JsValue::from_str("funcAddrs"),
        &js_sys::Uint32Array::from(&built.func_addrs[..]),
    )?;
    js_sys::Reflect::set(
        &out,
        &JsValue::from_str("mirrorOff"),
        &match built.mirror_off {
            Some(v) => JsValue::from_f64(v as f64),
            None => JsValue::NULL,
        },
    )?;
    js_sys::Reflect::set(
        &out,
        &JsValue::from_str("dirtyOff"),
        &match built.dirty_off {
            Some(v) => JsValue::from_f64(v as f64),
            None => JsValue::NULL,
        },
    )?;
    js_sys::Reflect::set(&out, &JsValue::from_str("runtimeOff"), &JsValue::from_f64(built.runtime_off as f64))?;
    // The run worker opens the title's storage before it links anything, so this is how it knows
    // to list the library's other titles as well (`opfs::stored_apps`).
    js_sys::Reflect::set(&out, &JsValue::from_str("launcher"), &JsValue::from_bool(launcher))?;
    // The module's BYTES, for the transpile cache (transpile-worker.js stores them and drops
    // them before posting the result - they are tens of MB).
    js_sys::Reflect::set(&out, &JsValue::from_str("wasm"), &js_sys::Uint8Array::from(&built.wasm[..]))?;
    Ok(out.into())
}

/// The transpile settings this worker's knobs select, as a short hex token for the transpile
/// cache's file name: [`vitaslop_transpiler::codegen_fingerprint`] after [`configure_transpiler`],
/// hashed. With the build it came from (transpile-worker.js) that is what names a stored module,
/// so a run with an instrumentation knob never loads a module built without it. Cheap: it reads
/// no game file.
#[wasm_bindgen]
pub fn transpile_settings_key() -> String {
    configure_transpiler();
    let mut s = 0xcbf2_9ce4_8422_2325u64;
    // The link's inline choices are baked into the module as well - see the runtime's
    // `inline_settings_fingerprint` for the A/B that loaded the wrong module without them.
    let settings = vitaslop_transpiler::codegen_fingerprint() + &vitaslop_runtime::vita::inline_settings_fingerprint();
    for byte in settings.bytes() {
        s = (s ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{s:016x}")
}

/// A mounted, linked title: the program plus the guest's files, however they are served.
struct Mounted {
    linked: vitaslop_runtime::link::LinkedProgram,
    /// OPFS-backed files, served on demand. `None` for the in-memory source.
    backing: Option<Box<dyn vitaslop_runtime::host::FileBacking>>,
    /// Decrypted files held in the heap. `None` for the OPFS source.
    resident: Option<vitaslop_runtime::ingest::vfs::MemVfs>,
    /// The add-ons `backing` also serves, by directory name (see `opfs::stored_addons`).
    addons: Vec<String>,
    /// The library titles `backing` also serves, by title id (see `opfs::stored_apps`).
    apps: Vec<String>,
    /// Whether the program can start another title (`vita::shell::launches_apps`).
    launcher: bool,
    nfiles: usize,
    decrypt_ms: f64,
}

/// The title's modules with the executable a `sceAppMgrLoadExec` named in the main
/// executable's place, when this run is that exec's process (`VITASLOP_MAIN_EXEC`, set by the
/// page that rebooted the emulator for it). The browser twin of native's
/// `RetailGuest::new_with_exec`: a launcher eboot that execs its real game would otherwise end
/// the run at frame 0 - MEASURED, a black screen for good on the phone.
fn with_main_exec(
    mut modules: Vec<vitaslop_runtime::ingest::pipeline::GameModule>,
    execs: Vec<vitaslop_runtime::ingest::pipeline::GameModule>,
) -> Result<Vec<vitaslop_runtime::ingest::pipeline::GameModule>, JsValue> {
    let Ok(path) = vitaslop_runtime::knobs::var("VITASLOP_MAIN_EXEC") else { return Ok(modules) };
    if path.trim().is_empty() {
        return Ok(modules);
    }
    let rel = vitaslop_runtime::ingest::pipeline::exec_rel_path(&path);
    let exec = execs.into_iter().find(|m| m.path == rel).ok_or_else(|| {
        JsValue::from_str(&format!("sceAppMgrLoadExec(\"{path}\"): the app carries no executable at {rel}"))
    })?;
    logging::note(&format!("exec: {path} replaces the main executable ({} KB)", exec.elf.len() / 1024));
    match modules.iter().position(|m| m.path == "eboot.bin") {
        Some(slot) => modules[slot] = exec,
        None => modules.push(exec),
    }
    Ok(modules)
}

/// Mount `source` and link it - everything up to, but not including, the transpile.
///
/// Shared by the run worker and the throwaway transpile worker, which BOTH need the same
/// linked program: one to build the module, one to run it. Linking twice is cheap (24 MB
/// of heap, tens of milliseconds off OPFS) and much cheaper than shipping the linked
/// program between workers.
async fn mount_and_link(source: JsValue) -> Result<Mounted, JsValue> {
    use vitaslop_runtime::ingest::pipeline::{decrypt_container, dump_root, mount_dump_lazy};
    use vitaslop_runtime::ingest::vfs::MemVfs;
    use vitaslop_runtime::link::link;

    let perf = global_performance().ok_or_else(|| JsValue::from_str("no performance clock"))?;
    let t_dec = perf.now();

    // What setup produces either way: the loadable modules, the guest's files (resident
    // or lazily backed), and how many files the title has.
    let mut backing: Option<Box<dyn vitaslop_runtime::host::FileBacking>> = None;
    let mut resident: Option<MemVfs> = None;
    let mut addons: Vec<String> = Vec::new();
    let mut apps: Vec<String> = Vec::new();
    let nfiles;
    let modules_elf;

    match Source::from_js(source)? {
        // The product path. Only the manifest and the loadable modules are read; the data
        // files stay in OPFS and are served a read at a time. That is what makes a
        // gigabyte-plus title fit a wasm32 heap at all - loading one costs more than the
        // whole address space allows once the JS side's copy is counted.
        Source::Opfs(reader) => {
            let vfs = opfs::OpfsVfs::new(reader);
            let root = dump_root(&vfs).ok_or_else(|| {
                JsValue::from_str(
                    "OPFS holds no decrypted dump - import the title (pkg + work.bin) first",
                )
            })?;
            let dump = mount_dump_lazy(&vfs, &root)
                .map_err(|e| JsValue::from_str(&format!("mount dump: {e:?}")))?;
            nfiles = dump.files.len();
            // The same open handles back the guest filesystem: a sync access handle takes
            // an exclusive lock, so opening a second set would fail rather than merely
            // cost something.
            // Correctness of this read path is covered by `e2e/opfs.mjs` against a
            // fixture, not re-proven here: verifying a gigabyte-sized title would cost
            // more than the boot it precedes.
            let reader = vfs.into_reader();
            // A rePatch overlay's executables replace the title's before anything links.
            let (rp_code, rp_addcont) = opfs::stored_repatch(&reader);
            let (mut modules, mut execs) = (dump.modules, dump.execs);
            if !rp_code.is_empty() {
                let code = vitaslop_runtime::ingest::repatch::read_code(&rp_code, |p| {
                    let path = format!("{}{p}", opfs::REPATCH_PREFIX);
                    let n = reader.size(&path).ok_or_else(|| format!("rePatch {p}: not stored"))?;
                    let mut buf = vec![0u8; n];
                    let got = reader.read_at(&path, 0, &mut buf);
                    if got != n {
                        return Err(format!("rePatch {p}: read {got} of {n} bytes"));
                    }
                    Ok(buf)
                })
                .map_err(|e| JsValue::from_str(&e))?;
                for m in &code {
                    logging::note(&format!("rePatch: {} replaces the title's ({} KB)", m.path, m.elf.len() / 1024));
                }
                vitaslop_runtime::ingest::repatch::apply_code(&mut modules, &mut execs, code);
            }
            modules_elf = with_main_exec(modules, execs)?;
            let stored = opfs::stored_addons(&reader);
            let stored_apps = opfs::stored_apps(&reader);
            let mut b = opfs::OpfsBacking::new(reader, dump.files_prefix);
            // The title's add-ons, served by the same reader under the mount the title
            // lists. One whose content id does not name the folder it was stored in is
            // refused: the name is what the title asks for, and a mismatch is an add-on
            // that is installed and never appears.
            for (dir, cid) in stored {
                match vitaslop_runtime::ingest::addcont::dir_name(&cid) {
                    Some(name) if name.eq_ignore_ascii_case(&dir) => {
                        b.add_mount(&format!("{}{dir}/files/", opfs::ADDONS_PREFIX), &format!("addcont0:/{name}"));
                        logging::note(&format!("add-on: {name}"));
                        addons.push(name.to_string());
                    }
                    _ => {
                        return Err(JsValue::from_str(&format!(
                            "add-on {dir:?} carries content id {cid:?}, which names a different add-on"
                        )))
                    }
                }
            }
            // The rest of the library, where a console keeps installed applications.
            for id in stored_apps {
                b.add_mount(&format!("{}{id}/", opfs::APPS_PREFIX), &format!("ux0:/app/{id}"));
                apps.push(id);
            }
            if !apps.is_empty() {
                logging::note(&format!("installed applications: {}", apps.join(" ")));
            }
            // The overlay goes over all of it, replacing what it carries - the plugin's rule.
            let n = b.overlay(&format!("{}{}", opfs::REPATCH_PREFIX, vitaslop_runtime::ingest::repatch::APP_DIR), "");
            if n > 0 {
                logging::note(&format!("rePatch: {n} file(s) laid over the title"));
            }
            for dir in rp_addcont {
                let prefix = format!("{}{}{dir}/", opfs::REPATCH_PREFIX, vitaslop_runtime::ingest::repatch::ADDCONT_DIR);
                let n = b.overlay(&prefix, &format!("addcont0:/{dir}"));
                logging::note(&format!("rePatch: {n} file(s) laid over add-on {dir}"));
                if !addons.iter().any(|a| a.eq_ignore_ascii_case(&dir)) {
                    addons.push(dir);
                }
            }
            backing = Some(Box::new(b));
        }

        // Bytes in memory. Kept for fixtures and for a title small enough not to care.
        // Each entry is RELEASED from the JS object as it is copied in, so the container
        // is not resident twice for the whole of setup.
        Source::Memory(obj) => {
            let mut vfs = MemVfs::new();
            let mut n = 0usize;
            for entry in js_sys::Object::entries(&obj).iter() {
                let pair: js_sys::Array = entry.into();
                let path =
                    pair.get(0).as_string().ok_or_else(|| JsValue::from_str("bad file path"))?;
                let bytes = js_sys::Uint8Array::new(&pair.get(1)).to_vec();
                let _ = js_sys::Reflect::delete_property(&obj, &JsValue::from_str(&path));
                vfs.insert(path, bytes);
                n += 1;
            }
            nfiles = n;
            let game = decrypt_container(&mut vfs)
                .map_err(|e| JsValue::from_str(&format!("decrypt: {e:?}")))?;
            // Freed before `link`, not after: link and transpile are the allocation peak.
            drop(vfs);
            modules_elf = with_main_exec(game.modules, game.execs)?;
            resident = Some(game.files);
        }
    }

    let modules = modules_elf
        .iter()
        .map(|m| loader::load(&m.elf))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| JsValue::from_str(&format!("load module: {e:?}")))?;
    // The module images are linked into one program from here on; the SELF bytes they
    // came from are dead weight during transpile, which is the peak.
    drop(modules_elf);
    // This run stands up the THREADED scheduler, so the host mirror block exists and is
    // refreshed at its resume point - which is what lets the RTC tick be read inline.
    // See `vitaslop_runtime::vita::set_preemptive_linking`.
    vitaslop_runtime::vita::set_preemptive_linking(true);
    // And whether its guest threads will run AT ONCE on several workers, which refuses the
    // inline forms that assume one runs at a time (see `vita::set_smp_linking`).
    vitaslop_runtime::vita::set_smp_linking(smp::enabled());
    let linked = link(modules);
    // Reset at once: the flag is process-wide and read only by `link`, so left set it would
    // make a later link in this process (a test, a second title) inline a clock read its
    // scheduler does not refresh.
    vitaslop_runtime::vita::set_preemptive_linking(false);
    let linked = linked.map_err(|e| JsValue::from_str(&format!("link: {e:?}")))?;
    let decrypt_ms = perf.now() - t_dec;
    // The heap high-water mark is PERMANENT: wasm linear memory grows and never shrinks,
    // so whatever setup peaks at is carried for the whole run. Sampling either side of
    // each stage is the only way to attribute it - a single number at the end cannot say
    // whether it is the emulator's steady state or a transient the run is still paying for.
    logging::note(&format!(
        "[setup] heap after decrypt+link: {} MB",
        wasm_heap_mb()
    ));
    let launcher = vitaslop_runtime::vita::shell::launches_apps(linked.imports.iter().map(|&(_, nid)| nid));
    Ok(Mounted { linked, backing, resident, addons, apps, launcher, nfiles, decrypt_ms })
}

async fn setup_game(
    source: JsValue,
    live: Arc<Mutex<InputState>>,
    prebuilt: Option<Prebuilt>,
    audio_ring: &JsValue,
) -> Result<GameSetup, JsValue> {
    let perf = global_performance().ok_or_else(|| JsValue::from_str("no performance clock"))?;
    let Mounted { linked, backing, resident, addons, apps, nfiles, decrypt_ms, .. } = mount_and_link(source).await?;

    // The host's location provider. Created and registered HERE rather than passed in by
    // each engine, because both engines want exactly the same cell and the exported
    // `worker_location_*` entry points find it through the thread-local registry - so an
    // engine that forgot to pass one would silently have no provider.
    let location: crate::location::SharedLocation =
        Arc::new(Mutex::new(crate::location::LiveLocation::default()));
    crate::location::set_shared_location(location.clone());
    let world = Box::new(BrowserWorld::new(live, location));
    let mut env = VitaEnv::new(linked.imports.clone(), linked.base, linked.mem_bytes, world);
    env.state.set_alloc_base(linked.alloc_base);
    env.state.set_process_param(linked.process_param);
    env.state.set_main_thread_request(linked.main_thread_request());
    env.state.set_modules(linked.loaded_modules.clone());
    env.state.set_unhandled_imports(linked.unhandled_imports.clone());
    env.state.set_tls_template(linked.tls_template);
    env.state.set_preemptive(true);
    // Audio output. The page owns the AudioContext (a main-thread API) and hands us the
    // shared ring its AudioWorklet drains; without one the default `NullSink` stands and
    // the run is silent. Say which, because a silent run has two very different causes -
    // no sink, or a guest producing nothing - and they need opposite investigations.
    // Movie playback goes through WebCodecs, reached by the same platform seam the desktop
    // uses for Media Foundation. A browser without WebCodecs reports "no decoder" when a
    // title opens a movie, and the title skips it - the run does not fail over a movie.
    env.state.video = Box::new(vitaslop_platform::video::H264Factory);
    env.state.audio_dec = Box::new(vitaslop_platform::audio_dec::AacFactory);

    match audio::WebAudioSink::new(audio_ring) {
        Some(sink) => {
            env.state.audio = Box::new(sink);
            logging::note("[audio] shared ring attached");
        }
        None => logging::note(
            "[audio] no ring supplied - this run is SILENT (the NullSink discards every grain)",
        ),
    }
    // Give the guest its files. From OPFS that is a backing - nothing is read until the
    // guest asks - and from memory it is a MOVE of the decrypted assets (for a large 3D
    // title that is hundreds of megabytes, and cloning them would double the tightest
    // memory budget we run in).
    if let Some(backing) = backing {
        env.state.set_file_backing(backing);
    }
    for name in &addons {
        env.state.note_addcont(name);
    }
    for id in &apps {
        env.state.note_installed_app(id);
    }
    env.state.mount_own_folder(&linked.imports.iter().map(|&(_, nid)| nid).collect::<Vec<_>>());
    if let Ok(param) = vitaslop_runtime::knobs::var("VITASLOP_APP_PARAM") {
        env.state.set_app_param(&param);
    }
    if let Some(files) = resident {
        for (path, bytes) in files.into_files() {
            env.state.add_file(&path, bytes);
        }
    }

    // The compiled guest module: either handed in already built, or built here.
    //
    // # Why building it elsewhere matters so much
    // Transpiling a retail title costs ~463 MB of transient heap (measured: 24 MB after
    // link, 487 MB after transpile), and **wasm linear memory never shrinks** - so a run
    // that transpiles in its own worker carries that half-gigabyte for its entire life,
    // on top of the guest's 512 MB and the engine's machine code for the module. The
    // worker was killed part-way through every long run.
    //
    // Built in a throwaway worker instead, the peak dies with that worker and only the
    // compiled `WebAssembly.Module` crosses over (it is structured-cloneable).
    let (module, mem_pages, mirror_off, dirty_off, host_off, transpile_ms, func_addrs, runtime_off) = match prebuilt {
        Some(p) => {
            logging::note(&format!(
                "[setup] using a PREBUILT module (transpiled in a throwaway worker); \
                 emulator heap {} MB; guest region {}",
                wasm_heap_mb(),
                if p.host_off == 0 { "a memory of its own".to_string() } else { format!("inside the emulator's memory at {:#x}", p.host_off) }
            ));
            browser_sched::record_function_addresses(p.func_addrs.clone());
            (p.module, p.mem_pages, p.mirror_off, p.dirty_off, p.host_off, 0.0, p.func_addrs, p.runtime_off)
        }
        None => {
            // Transpiling here: reserve the region here too, so this path and the prebuilt
            // one run the same memory layout.
            let host_off = reserve_guest_region()?;
            let built = transpile_here(&linked, &perf, host_off)?;
            let module = browser_sched::compile_module(&built.wasm).await?;
            let addrs = built.func_addrs;
            (module, built.mem_pages, built.mirror_off, built.dirty_off, host_off, built.ms, addrs, Some(built.runtime_off))
        }
    };
    let runtime = runtime_code(&linked, host_off, func_addrs, runtime_off);

    let main_sp = main_stack_top(linked.base, linked.mem_bytes);
    // `VITASLOP_SMP=1`: the guest's threads run in parallel on guest workers (`smp.rs`). The
    // transpile was told the same thing (`transpile_here`), so the module and the scheduler agree.
    let sched = if smp::enabled() {
        logging::note(&format!(
            "[smp] PARALLEL guest threads: {} guest worker(s) - this run is NOT deterministic",
            smp::worker_count()
        ));
        browser_sched::BrowserSched::from_linked_smp(
            module,
            &linked.image,
            linked.base,
            mem_pages,
            mirror_off,
            dirty_off,
            host_off,
            &linked.module_inits,
            main_sp,
            env,
            audio_ring,
            runtime,
        )
        .await?
    } else {
        browser_sched::BrowserSched::from_linked(
            module,
            &linked.image,
            linked.base,
            mem_pages,
            mirror_off,
            dirty_off,
            host_off,
            &linked.module_inits,
            main_sp,
            env,
            runtime,
        )?
    };

    Ok(GameSetup {
        sched,
        nfiles,
        n_modules: linked.module_inits.len(),
        image_kib: linked.image.len() / 1024,
        decrypt_ms,
        transpile_ms,
        unhandled_imports: linked.unhandled_imports.len(),
    })
}

/// Verify the OPFS read path against a `syncReader`, over every key under `prefix`.
///
/// Exported so the browser e2e suite can test the real production read path on a small
/// fixture, in seconds, instead of the property being re-proven at every boot of a
/// gigabyte-sized title. What it checks is the difference between whole-file reads (which
/// setup exercises, via the loadable modules) and OFFSET reads (which only the guest
/// exercises): if offsets are wrong, nothing complains - the guest is simply handed the
/// wrong bytes and traps deep in its own code much later, with nothing pointing at
/// storage. That is exactly how it failed the first time.
///
/// Returns a one-line summary on success; an `Err` naming the first disagreeing byte
/// otherwise.
#[wasm_bindgen]
pub fn opfs_verify(reader: JsValue, prefix: &str) -> Result<String, JsValue> {
    let backing = opfs::OpfsBacking::new(opfs::OpfsReader::new(reader)?, prefix);
    backing.verify_all().map_err(|e| JsValue::from_str(&e))
}

/// Set a `VITASLOP_*` knob for this run, from the page.
///
/// The browser has NO environment: on `wasm32-unknown-unknown` `std::env::var` always
/// reports a knob as unset and `std::env::set_var` fails outright, so without this the
/// browser build can only ever run the default configuration. That is not cosmetic - one
/// retail racer needs `VITASLOP_FRAME_TOPUP=0` to finish loading at all, and with the
/// default clock it sits on its loading screen forever, which reads as an emulator bug
/// rather than as an unreachable knob.
///
/// Call this BEFORE `run_game`/`run_game_worker`; the readers latch their values once.
/// A knob whose reader does not consult the override table panics here rather than being
/// silently ignored - see `vitaslop_runtime::knobs::OVERRIDABLE`.
#[wasm_bindgen]
pub fn set_knob(name: &str, value: &str) {
    vitaslop_runtime::knobs::set_override(name, value);
    // Not latched by a reader: the allocator cannot read a knob, so the switch is thrown here.
    if name == "VITASLOP_HEAP_BIG_GROW" {
        vitaslop_platform::heap::route_all_allocations(value.trim() != "0");
    }
    // The owner ledger is armed here for the same reason: see `heap::owners`.
    if name == "VITASLOP_HEAP_OWNERS" {
        vitaslop_platform::heap::track_owners(value.trim().parse::<usize>().unwrap_or(0) * 1024);
    }
}

/// Read a knob from JavaScript - a guest worker's script shares the override table (it is in
/// the shared memory) but has no other way to see it. See `VITASLOP_JS_PROFILE`.
#[wasm_bindgen]
pub fn get_knob(name: &str) -> Option<String> {
    vitaslop_runtime::knobs::var(name).ok()
}

/// The guest's current display frame, for a worker script that has to start something at a
/// FRAME rather than after a guess at wall time (`VITASLOP_JS_PROFILE`).
#[wasm_bindgen]
pub fn guest_frame() -> f64 {
    vitaslop_runtime::sched::current_frame() as f64
}

/// Supply the font that STANDS IN for the console's system font.
///
/// `sceFontOpen` / `scePvfOpen` open one of the console's own installed fonts by index. Those
/// are the vendor's assets and are not shipped here, so the open is refused - and a title that
/// renders its strings through the system font then draws them all from an empty glyph atlas,
/// which reaches the screen as BLANK OR BLACK areas where its dynamic text belongs (measured on
/// the golf title: an opaque black rectangle over the club list and black bars over half the
/// course-settings screen).
///
/// The desktop can probe a host font path for a substitute. The browser has no filesystem and
/// no environment, so the bytes have to come in from the page - which is what this is. Call it
/// BEFORE `run_game`/`run_game_worker`; the resolution latches on first use.
///
/// Not calling it is a supported state, not a failure: the refusal is then reported and the
/// title runs with no dynamic text, exactly as on a device with no font installed.
#[wasm_bindgen]
pub fn set_system_font(bytes: &[u8]) {
    vitaslop_runtime::font::system::set_bytes(bytes.to_vec());
}

// ===========================================================================
// THE GUEST'S OWN SAVED STATE
// ===========================================================================
//
// >>> THE EMULATOR NEVER TOUCHES STORAGE HERE. It produces a container's bytes and
// consumes them, and JS puts them somewhere (`web/gamedata.js`, an OPFS directory that is
// not the one the title lives in). That split is deliberate: writing a save is
// ASYNCHRONOUS in a browser, and a guest frame cannot await, so the only way the two can
// meet is for the frame to hand over finished bytes and let the event loop do the rest.
//
// It also means the rule about WHAT may be persisted lives in exactly one place -
// `vitaslop_runtime::gamedata`, which refuses anything that is not on the guest's writable
// mounts - rather than being restated in JS where it could drift away from the Rust.

/// How the run reaches the page's storage: what to restore before the guest starts, and
/// where to hand each later export.
struct Persist {
    /// The container stored for this title, if there is one.
    restore: Option<Vec<u8>>,
    /// Called with a `Uint8Array` of the whole container whenever the save has changed.
    /// The JS side owns the write, including coalescing writes that arrive while one is
    /// still in flight.
    save: Option<js_sys::Function>,
    /// The title id, for the container's README only.
    title: String,
}

impl Persist {
    /// Read the `{ data, save, titleId }` object the worker passes, or an empty one for a
    /// run with no persistence (the main-thread page, the e2e fixtures).
    fn from_js(v: &JsValue) -> Persist {
        if v.is_undefined() || v.is_null() {
            return Persist { restore: None, save: None, title: String::new() };
        }
        let get = |k: &str| js_sys::Reflect::get(v, &JsValue::from_str(k)).unwrap_or(JsValue::UNDEFINED);
        let data = get("data");
        let restore = (!data.is_undefined() && !data.is_null())
            .then(|| js_sys::Uint8Array::new(&data).to_vec());
        let save = get("save").dyn_into::<js_sys::Function>().ok();
        let title = get("titleId").as_string().unwrap_or_default();
        Persist { restore, save, title }
    }
}

// The live run's host, kept so an out-of-band flush (the page going away) can reach it.
//
// A `try_lock`, never a `lock`: the guest can be suspended inside a host call with the
// mutex held, and a page-hide handler that BLOCKED there would hang the worker on the way
// out. A refused flush is at worst the last few seconds of play, and it says so.
thread_local! {
    static PERSIST_HOST: RefCell<Option<Arc<Mutex<VitaEnv>>>> = const { RefCell::new(None) };
    static PERSIST_TITLE: RefCell<String> = const { RefCell::new(String::new()) };
}

/// Export the run's game data RIGHT NOW, for the page to write before it goes away.
/// Returns the container as a `Uint8Array`, or `null` when there is no run, nothing has
/// changed, or the guest is mid-host-call and the host cannot be borrowed.
#[wasm_bindgen]
pub fn flush_game_data() -> JsValue {
    let title = PERSIST_TITLE.with(|t| t.borrow().clone());
    PERSIST_HOST.with(|h| {
        let borrowed = h.borrow();
        let Some(host) = borrowed.as_ref() else { return JsValue::NULL };
        let Ok(mut guard) = host.try_lock() else {
            web_sys::console::warn_1(&JsValue::from_str(
                "[gamedata] could not flush now - the guest is inside a host call. The last \
                 periodic flush stands; nothing is lost beyond what was saved since it.",
            ));
            return JsValue::NULL;
        };
        if !guard.state.game_data_dirty() {
            return JsValue::NULL;
        }
        let bytes = guard.state.game_data().to_zip(&title);
        guard.state.clear_game_data_dirty();
        js_sys::Uint8Array::from(&bytes[..]).into()
    })
}

/// Describe a container without running anything, for the page's upload confirmation.
///
/// The point is that the answer comes from the SAME parser the run uses, refusals and all,
/// so what the user is told at upload time is what will actually be restored. A second
/// implementation in JS would eventually say something the run does not do.
#[wasm_bindgen]
pub fn game_data_describe(zip: &[u8]) -> Result<String, JsValue> {
    let (data, refused) = vitaslop_runtime::gamedata::GameData::from_zip(zip)
        .map_err(|e| JsValue::from_str(&e))?;
    let mut out = data.summary();
    if !refused.is_empty() {
        out.push_str(&format!(
            " - and {} entr(y/ies) that name something outside the guest's saved state, \
             which will be REFUSED: {}",
            refused.len(),
            refused.join(", ")
        ));
    }
    Ok(out)
}

/// Boot the REAL retail title LIVE on the MAIN THREAD: decrypt + link + transpile, then
/// run the guest frame-by-frame through the JSPI preemptive scheduler, rendering each
/// freshly-executed frame to the WebGPU `canvas` through the general GXM renderer and
/// feeding real input (pointer/keyboard on the canvas) through the browser [`BrowserWorld`]. Returns after setup once the live
/// loop is spawned; the loop then runs on the event loop, updating the on-page FPS
/// meter and status. `max_frames` bounds the run (display flips); `max_rounds` is unused
/// (kept for API compatibility - the live loop caps rounds per frame).
///
/// Note: instantiating the title's (large) transpiled module synchronously mid-run
/// needs the `WebAssemblyUnlimitedSyncCompilation` flag on the main thread; the worker
/// entry ([`run_game_worker`]) is the flag-free production home.
#[wasm_bindgen]
pub async fn run_game(
    canvas: JsValue,
    files: JsValue,
    max_frames: u32,
    max_rounds: f64,
) -> Result<String, JsValue> {
    let _ = max_rounds;
    crate::logging::install_panic_hook();
    logging::init();

    let live: Arc<Mutex<InputState>> = Arc::new(Mutex::new(InputState::default()));
    // The main thread has no throwaway-worker option (it cannot spawn one and wait
    // synchronously mid-run), so it always transpiles in place.
    let setup = setup_game(files, live.clone(), None, &JsValue::UNDEFINED).await?;

    // Acquire WebGPU on the canvas and wire live input, then hand both to the live loop.
    let canvas: HtmlCanvasElement = canvas.dyn_into()?;
    canvas.set_width(WIDTH);
    canvas.set_height(HEIGHT);
    input::install_listeners(&canvas, &live);
    let report = Report::dom();
    let playback =
        LivePlayback::new(wgpu::SurfaceTarget::Canvas(canvas), None, report.clone()).await?;

    let status = setup.status("main thread");
    logging::note(&status);
    // NO PERSISTENCE ON THIS PATH, deliberately. This is the harness page (`game.html`),
    // which is handed a file map rather than a stored title and so has no title id to key
    // a save by - and a scripted boot that silently wrote a save would make the NEXT run of
    // the same fixture start from a different state, which is the one thing a boot probe
    // must not do. The product path is `run_game_worker`.
    wasm_bindgen_futures::spawn_local(live_loop(
        setup.sched,
        playback,
        report,
        max_frames as u64,
        None,
    ));
    Ok(status)
}

/// Boot the REAL retail title LIVE INSIDE A WEB WORKER: the same run as [`run_game`] but
/// presenting to a transferred `OffscreenCanvas` and reporting metrics through
/// `report_fn` (which the worker turns into a `postMessage` the page applies to its FPS/
/// status elements, since a worker has no DOM). This is the production home: a worker
/// allows synchronous instantiation of the title's large transpiled module at any size,
/// so it needs no `WebAssemblyUnlimitedSyncCompilation` flag (the one main-thread
/// caveat), and it is where the later multi-worker SMP step lands. Input is the page's
/// forwarded pointer/keyboard/pad, or a playbook.
#[wasm_bindgen]
pub async fn run_game_worker(
    offscreen: JsValue,
    files: JsValue,
    max_frames: u32,
    report_fn: js_sys::Function,
    prebuilt: JsValue,
    audio_ring: JsValue,
    persist: JsValue,
    // `{ name, source }`: a playbook to drive input with (see `playbook`), or undefined.
    playbook: JsValue,
) -> Result<String, JsValue> {
    crate::logging::install_panic_hook();
    vitaslop_platform::heap::set_thread_owner(vitaslop_platform::heap::Owner::RunWorker);
    logging::init();
    // >>> BEFORE ANYTHING ALLOCATES A CACHE. Every memory budget in the engine is scaled by what
    // this reports, and a budget read before it lands would be the desktop-sized one.
    report_device_memory();
    // >>> THE PHASE CLOCK BELONGS TO THIS WORKER, AND IT WAS BEING INSTALLED IN THE WRONG ONE.
    //
    // `transpile_here` also calls this - and `transpile_here` normally runs in a THROWAWAY
    // worker, so its `set_clock` died with that worker and the RUN worker never had one. On
    // `wasm32` `perf::scope` returns `None` without a clock, so **every phase timer in the
    // browser was silently inert**: a run with `VITASLOP_PERF=1` printed the guest-access
    // counts (which need no clock) and an EMPTY phase table, which reads as "no phase costs
    // anything" rather than "nothing was measured".
    // [[vitaslop-instrument-failure-imitating-its-subject]]
    vitaslop_runtime::perf::set_clock(browser_sched::perf_clock);
    vitaslop_runtime::host::set_host_wall_clock(smp::abs_ms);

    let live: Arc<Mutex<InputState>> = Arc::new(Mutex::new(InputState::default()));
    // Register the shared input cell so the page's forwarded pointer/keyboard messages
    // (via the exported worker_input_* functions) reach this run's world.
    input::set_worker_input(live.clone());
    // `prebuilt` is a module a throwaway worker already transpiled and compiled. Passing
    // one keeps the transpile's ~463 MB peak out of THIS worker's heap, which it could
    // never give back - see the note in `setup_game`.
    let setup =
        setup_game(files, live, Prebuilt::from_js(&prebuilt)?, &audio_ring).await?;

    // >>> THE SAVE GOES BACK IN BEFORE THE GUEST RUNS, AND THERE IS NO SECOND CHANCE.
    //
    // `setup_game` mounts, links and compiles; no guest instruction has executed yet, and
    // the title's first frame is where it opens its savedata. Restoring any later would
    // hand a running title a filesystem that changed under descriptors it already holds.
    let persist = Persist::from_js(&persist);
    if let Some(bytes) = persist.restore.as_ref() {
        match vitaslop_runtime::gamedata::GameData::from_zip(bytes) {
            Ok((data, refused)) => {
                let report = setup.sched.host.lock().unwrap().state.restore_game_data(&data);
                logging::note(&format!("[gamedata] {report}"));
                if !refused.is_empty() {
                    // Loud, not swallowed: an entry outside the guest's own saved state is
                    // either a corrupted container or one that was built to reach the
                    // installed title, and both are worth saying out loud.
                    tracing::warn!(
                        target: "vitaslop::gamedata",
                        refused = refused.len(),
                        first = refused[0].as_str(),
                        "this title's stored game data names path(s) outside the guest's own \
                         saved state. They were REFUSED - nothing outside a savedata mount \
                         is ever written - and the rest of the container was restored."
                    );
                }
            }
            // A save that will not parse must not take the run down: the title boots with a
            // fresh profile, which is what a console does with a corrupt save, and the
            // reason is on the page rather than in a console nobody is holding.
            Err(e) => tracing::warn!(
                target: "vitaslop::gamedata",
                error = %e,
                "this title's stored game data could not be read, so the run starts with \
                 NOTHING restored. The stored container is left alone - download it from \
                 the launcher if you want to keep it - and this run will overwrite it when \
                 the title next saves."
            ),
        }
    }
    // Reachable from `flush_game_data`, for the flush the page asks for on its way out.
    PERSIST_HOST.with(|h| *h.borrow_mut() = Some(setup.sched.host.clone()));
    PERSIST_TITLE.with(|t| *t.borrow_mut() = persist.title.clone());

    let offscreen: web_sys::OffscreenCanvas = offscreen.dyn_into()?;
    offscreen.set_width(WIDTH);
    offscreen.set_height(HEIGHT);
    let report = Report::callback(report_fn);
    let playback =
        LivePlayback::new(wgpu::SurfaceTarget::OffscreenCanvas(offscreen.clone()), Some(offscreen), report.clone()).await?;

    let status = setup.status("web worker");
    logging::note(&status);
    // The playbook engine starts before the live loop runs a guest instruction, so it sees the
    // first pad read.
    playbook::start(&playbook)?;
    wasm_bindgen_futures::spawn_local(live_loop(
        setup.sched,
        playback,
        report,
        max_frames as u64,
        Some(persist),
    ));
    Ok(status)
}

// The live run: step the guest one display frame, render it through the general GXM
// renderer, pace to the display refresh, repeat - until `max_frames` flips or the run
// ends. This is what makes the browser build *live* (the guest computes each frame on
// demand and reacts to input) rather than replaying a canned capture. The presented
// FPS the meter shows is the true combined guest-CPU + render cadence.
// The `(sound seconds, clock seconds)` the last diagnostics panel read, so the next one
// can report the RATE between them rather than only the run's cumulative total. See the
// `CLOCK vs PICTURE vs SOUND` line for why the cumulative figure cannot answer "is the
// audio path keeping up". A worker is single-threaded, so a thread-local Cell is the whole
// mechanism.
thread_local! {
    static SOUND_CLOCK_WINDOW: std::cell::Cell<(f64, f64)> = const { std::cell::Cell::new((0.0, 0.0)) };
}

async fn live_loop(
    mut sched: browser_sched::BrowserSched,
    mut playback: LivePlayback,
    report: Report,
    max_frames: u64,
    persist: Option<Persist>,
) {
    // A small render target a title reads on the CPU is completed at its own
    // `sceGxmEndScene` - asynchronously here, the thread parked meanwhile. See
    // `VitaState::complete_scene_async` and `browser_sched::EarlyCompleter`.
    sched.host.lock().unwrap().state.complete_scene_async = true;
    // `VITASLOP_SIGNATURE_EVERY=<n>`: how often the running signature is printed, mirroring the
    // desktop knob of the same name. 0 (the default) prints none.
    let sig_every: u64 = vitaslop_runtime::knobs::var("VITASLOP_SIGNATURE_EVERY")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    // >>> ONLY FOLD THE DETERMINISM SIGNATURE WHEN SOMETHING WILL READ IT.
    //
    // Folding hashes every retired scene's vertices, indices and uniforms: about 3 MB a frame on
    // one title's race, MEASURED at 7.9% of the whole frame. A live player session never reads
    // the number, so it is folded only when asked for - `VITASLOP_SIGNATURE=1`, or a running
    // trace interval - the same rule as the desktop. `Capture::signature` refuses rather than
    // returning a partial hash when this was off, so getting it wrong is loud.
    let want_sig = vitaslop_runtime::knobs::flag("VITASLOP_SIGNATURE") || sig_every != 0;
    sched.host.lock().unwrap().state.capture.set_signature_wanted(want_sig);
    // The one frame whose per-SCENE digests are printed, if any. See the print site.
    // `<frame>` or `<frame>:<draw>` - split BEFORE parsing, or the two-part form silently
    // disables the whole diagnostic.
    let frame_digest_at: Option<u64> = vitaslop_runtime::knobs::var("VITASLOP_FRAME_DIGEST")
        .ok()
        .and_then(|v| v.split(':').next().and_then(|n| n.trim().parse().ok()));
    let perf = global_performance();

    // Real-time pacing: advance the guest at 60 Hz of WALL-CLOCK time, not as fast as
    // the event loop ticks. Without this the game runs too fast on a >60 Hz display
    // (rAF fires 120x/s) or in a worker (setTimeout is not vsync-paced). An accumulator
    // catches up if a frame ran long, capped so the multi-second boot frame does not
    // trigger a catch-up spiral.
    const FRAME_MS: f64 = 1000.0 / 60.0;
    const MAX_CATCHUP_MS: f64 = 4.0 * FRAME_MS;

    // Rolling per-frame timing, so the page can report the CPU-bound throughput (guest
    // execution, independent of the pacing) separately from the paced present rate.
    // Early frames (boot to first flip + JIT warmup) are excluded.
    const WARMUP_FRAMES: u64 = 6;
    const PERF_WINDOW: u32 = 30;
    let mut cpu_ms = 0.0f64;
    let mut cpu_frames = 0u32;
    // >>> THE WINDOW'S WORST FRAME, WITH THE GUEST WORK IT DID - because a mean cannot see a
    // >>> DIP and a wall-clock spike alone cannot say whose it is.
    //
    // The panel reports a thirty-frame mean, so a frame that costs twice the mean is averaged
    // into a number that still looks healthy, and the frame rate the person holding the phone
    // reports is the one the panel cannot show. MEASURED on a fighting title in the desktop
    // browser: a steady 6.0 ms/frame at 197 draws, spiking to 13.4 ms at 145 draws with host
    // calls at 1.0 ms and render at 0.7 - so 12 ms of the spike had no owner on the panel at
    // all, and nothing here could say whether the GUEST did more work or WE stalled.
    //
    // The fuel delta is what separates those, and it is the whole reason this exists: fuel
    // counts executed guest instructions, so a spike with fuel UP is the title doing more and a
    // spike with fuel FLAT is ours - a collection, an allocation, a blocking call. Those are
    // opposite fixes, and reading a wall-clock spike without this number has to guess between
    // them [[vitaslop-a-count-needs-its-window]].
    let mut worst_cpu: (f64, u64, u64, u64) = (0.0, 0, 0, 0);
    let mut fuel_prev = 0u64;
    let mut fuel_win = 0u64;
    let mut render_ms = 0.0f64;
    let mut presents = 0u32;
    // >>> THE HOST-CALL SHARE OVER THE SAME WINDOW AS `cpu_ms`, BECAUSE THAT IS THE
    // >>> COMPARISON THE WHOLE FORK TURNS ON.
    //
    // The per-frame status line already carries this frame's host-call estimate, and that is
    // the wrong number to read against `cpu`: `cpu` is a THIRTY-FRAME MEAN and the estimate
    // beside it was ONE frame's, sampled - the noisiest quantity on the line against the
    // steadiest. Read that way, the frame after a fast-forward said 3.6 of 10 ms, which
    // describes that frame and nothing else. These accumulate over exactly the frames
    // `cpu_ms` does (warmup excluded, reset with it), so the panel can state the split as a
    // share instead of leaving it to be eyeballed across two windows.
    let mut hc_win_ms = 0.0f64;
    let mut hc_win_est_ms = 0.0f64;
    let mut hc_win_calls = 0u64;
    let mut hc_win_samples = 0u64;
    // >>> THE LAST PUBLISHED RENDER SPLIT, SO THE HEARTBEAT CARRIES IT TOO.
    //
    // The split is recomputed every `PERF_WINDOW` presents and written to the PAGE, where it
    // overwrites its predecessor - so a run's cost is only ever readable as "what it is now",
    // and a run that starts fast and ends slow reads exactly like a run that was always slow.
    // The heartbeat is the one line that goes to the CONSOLE on a cadence, so a run's cost over
    // TIME is a thing the log has only if the split rides along on it.
    let mut last_perf = String::new();
    // The SMP panel line's window baseline (see `smp::SmpRun::report`).
    let mut smp_snap = smp::SmpSnapshot::default();
    // Whether the present overlaps the guest's next frame (`smp::overlap`) - fixed for the run.
    let smp_overlap = sched.smp().is_some() && smp::overlap();
    // >>> WHERE THE WALL CLOCK WENT, WHICH NO OTHER COUNTER ON THIS PAGE ACCOUNTS FOR.
    //
    // `cpu` is per GUEST FRAME and `render` is per PRESENT, and when the loop runs more than
    // one frame per present neither of them - nor their sum - is a second of wall clock. A
    // race window here measured 11.6 ms of cpu and 2.8 of render at 28 fps and 2.0 frames per
    // present: 728 ms of the second is described and 272 ms is not, and "27% of the run is
    // somewhere else" is not a thing any existing line could have said.
    //
    // So the pacing accounts for ITSELF: ticks, the sleep it asked for, the sleep it actually
    // got, and how many guest frames each tick ran. That last one is the whole pacing policy
    // in one number - a loop that runs two frames and presents once is throwing away half the
    // pictures it computed, and it does so silently.
    let mut ticks = 0u32;
    let mut sleep_ms = 0.0f64;
    // What the loop ASKED to wait, against `sleep_ms` which is what it got. The difference is
    // the pacing error, and with one guest frame per tick every millisecond of it is emulated
    // time the run never gets back: the tick period becomes `work + sleep + overshoot` while
    // the guest advances by exactly one frame either way.
    let mut sleep_asked_ms = 0.0f64;
    // The movie counters as of the last panel report, so the panel can publish a RATE over the
    // window rather than an average over a run the movie was not playing for all of.
    let mut last_movie = (0u64, 0u64, 0u64, 0u64);
    // Artificial per-frame guest cost, for exercising the behind-the-clock branch of this loop
    // on a machine that is not behind. See where it is spent, below.
    let slow_frame_us: f64 = vitaslop_runtime::knobs::var("VITASLOP_SLOW_FRAME_US")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0.0);
    // `VITASLOP_HITCH_AT=<frame>:<ms>` - a TEST RIG: spin the run worker for `ms` once, after
    // frame `frame` runs - one long hitch, as the phone's dumps show (a 7.6 s frame), so what
    // the pacing and the GPU budget do AFTER one can be seen on a desktop that never hitches.
    let mut hitch_at: Option<(u64, f64)> = vitaslop_runtime::knobs::var("VITASLOP_HITCH_AT").ok().and_then(|v| {
        let (f, ms) = v.split_once(':')?;
        Some((f.trim().parse().ok()?, ms.trim().parse().ok()?))
    });
    // `VITASLOP_BROWSER_UNPACED=1`: a MEASUREMENT mode - run the next frame the moment the last
    // one is presented, never waiting for the wall clock. One frame and one present per tick,
    // exactly as paced play, so `fps` then reads the machine's CAPACITY (what a paced run's
    // `slept` only implies) and `% speed` goes past 100. Audio overruns by design. It is how
    // two engines with headroom are compared: a capped 30 fps title reads "100% speed" on both.
    let unpaced = vitaslop_runtime::knobs::flag("VITASLOP_BROWSER_UNPACED");
    let mut tick_span_ms = 0.0f64;
    let mut acc_at_tick_ms = 0.0f64;
    let mut saturated_ticks = 0u32;
    // Guest frames run by the tick loop itself, and the largest number any one tick ran.
    //
    // Counted rather than derived from `cpu_frames / ticks`: that ratio read 2.00 in a build
    // whose loop is HARD-CAPPED at one frame per tick, which is not a number the code can
    // produce - so one of the two counters is measuring something other than what its name
    // says, and a ratio cannot say which. This pair can.
    let mut tick_frames = 0u64;
    let mut tick_frames_max = 0u32;
    // Emulated time charged to the wall-clock budget, summed over the frames the tick loop
    // ran. Divided by those frames it is the title's own frame period in GAME time - 16.7 ms
    // for a 60 Hz title, 33.3 for a 30 Hz one - which is the number the pacing now spends
    // against the wall clock, so a run that is going too fast or too slow can be read here
    // rather than inferred from the frame rate.
    let mut charged_ms = 0.0f64;
    // The clock's OWN advance per frame, floor gain included - what `% speed` means. `charged_ms`
    // is the pacer's charge, which leaves the floor's gain out (see `pace_floor_free`).
    let mut clock_adv_ms = 0.0f64;
    // Game time the one-period floor charged beyond the clock's own advance - see `pace_refund`.
    let mut pace_debt = 0.0f64;
    // The wall floor's cumulative gain at the last charge - see `pace_floor_free`.
    let mut floor_seen_us = 0u64;
    let mut idle_ticks = 0u32;
    // Cumulative guest-store epoch wraps at the start of the current perf window, so the
    // window's own count is a difference rather than a running total that only grows.
    let mut epoch_wraps_at_window_start = 0u64;
    let mut many_calls_at_window_start = 0u64;
    let mut many_ranges_at_window_start = 0u64;
    let mut pf_fetched_at_window_start = 0u64;
    let mut pf_skipped_at_window_start = 0u64;
    let mut epoch_rebases_at_window_start = 0u64;
    // >>> THE MOST EXPENSIVE FRAMES OF THE WHOLE RUN, AND THE FRAME/PRESENT TOTALS.
    //
    // Every other instrument on this page describes a WINDOW - the last thirty presents - which
    // is the right shape for a steady state and useless for the one question a user actually
    // asks: "it hung from frame 1 to frame 600, what was it doing?" By the time the panel can be
    // read, the window has moved past the thing that needs explaining, and the per-frame console
    // lines (`VITASLOP_BROWSER_HEARTBEAT_MS=0`) are on a console a phone does not show.
    //
    // These are cumulative for the run, so ONE panel grabbed after the stall answers it: a
    // single enormous frame, a few hundred merely slow ones, and presents being dropped are
    // three different defects with three different fixes, and the top-N list plus the
    // frames-against-presents ratio separates them. `(frame, guest ms, host calls)`, kept
    // smallest-first so the cheapest is always at index 0.
    const SLOWEST_KEPT: usize = 12;
    // The display-gap list keeps more: a run's menus and loads take a dozen places on their own,
    // and the in-fight freezes are the ones that list exists for.
    const GAPS_KEPT: usize = 40;
    let mut slowest: Vec<(u64, f64, u64)> = Vec::new();
    // >>> AND THE FRAMES THAT LOST TIME, WHICH IS NOT THE SAME LIST. `slowest` ranks by how long a
    // frame's guest run took, and the longest frames of a run are its LOADS - the title computing
    // for a second between flips, with the emulated clock advancing that whole second too, i.e.
    // at 100% speed. The frames that cost speed are the ones whose WALL time exceeded the
    // emulated time they advanced. This ranks by that DEFICIT (wall ms from the previous frame's
    // completion to this one's, minus the emulated ms the frame advanced), so a load that keeps
    // pace ranks nowhere and a 30 ms hitch in steady play ranks first. Each entry carries where
    // the wall went: this frame's guest run, and the present made since the previous frame
    // (`P` presented, `s` declined), and under SMP the time this worker spent SERVING the guest
    // workers' forwarded host calls (`serve_for`) - where a load's I/O lands. Warm-up frames are
    // left out - boot is not gameplay.
    // `(frame, deficit ms, wall ms, guest ms, present ms, presented, serve ms, contents)`,
    // smallest first. `contents` is what the frame's span DID (`frame_contents`): pipelines
    // built and whose time that was, textures, targets, draws, and under SMP each guest
    // worker's busy ms - the split that says which slow frame is which kind.
    let mut deficit_worst: Vec<(u64, f64, f64, f64, f64, bool, f64, String)> = Vec::new();
    let mut frame_mark = StallMark::now();
    // >>> THE LONGEST DISPLAY GAPS: wall time between two presents that were actually SHOWN.
    //
    // The lost-time list above cannot see a declined present - the guest keeps pace, so no
    // emulated time is lost - but the SCREEN froze for it. MEASURED (phone, a fighting title's fight, job 061):
    // 136 presents declined while new pipelines compiled, and the lost-time list's worst in-fight
    // frame was 11 ms. The user sees hiccups mid-fight and a fighter's intro cut short; this is
    // the list that measures what they see.
    // `(gap ms, frame, presents declined in the gap, of those for a pipeline compile, for the GPU
    // budget, contents since the last shown present)`, smallest first.
    let mut gap_worst: Vec<(f64, u64, u32, u64, u64, String)> = Vec::new();
    let mut gap_last_shown = 0.0f64;
    let mut gap_declined = 0u32;
    let mut gap_mark = StallMark::now();
    // The GAME's own time and flips at the last shown present: a gap whose game time matches its
    // wall time is the title not flipping (a real Vita shows that hitch too); a gap with little
    // game time in it is ours.
    let mut gap_game0 = (0u64, 0u64);
    let mut gap_defer0 = 0u64;
    let mut gap_budget0 = 0u64;
    let mut gap_busy0: Vec<u64> = Vec::new();
    let mut gap_total = (0u64, 0.0f64);
    let mut busy_prev: Vec<u64> = sched.smp().map(|s| s.worker_busy_us()).unwrap_or_default();
    let mut last_serve_ms = 0.0f64;
    // The wait the PACER asked for inside `last_serve_ms` / the tick (`due_in` when positive):
    // time the emulated clock was AHEAD and deliberately gave back, which is not lost. MEASURED
    // on the phone (a golf title, job 016): without it the list's worst non-load frames were
    // `serve 84` - five display periods of the pacer repaying a 30 Hz frame's 33 ms charge.
    let mut last_asked_ms = 0.0f64;
    let mut deficit_total_ms = 0.0f64;
    let mut deficit_frames = 0u64;
    let mut last_frame_done_ms = 0.0f64;
    let mut last_frame_clock_us = 0u64;
    let mut last_present_ms = 0.0f64;
    let mut last_present_shown = true;
    let mut frames_total = 0u64;
    let mut presents_total = 0u64;
    // The display-flip count when real-time pacing began, so the movie report's
    // per-displayed-frame ratio has the same window its numerator does.
    let mut frames_at_pace_start = 0u64;
    // >>> RENDER HISTORY OF FRAMES THAT WERE NEVER PRESENTED - see `carry_unpresented`.
    let mut carried: Vec<vitaslop_runtime::capture::Scene> = Vec::new();
    let mut display_addrs: std::collections::HashSet<u32> = std::collections::HashSet::new();

    // How long a fast-forward tick may run before returning to the event loop. Long
    // enough that the fast-forward is CPU-bound rather than paced by the tick rate
    // (`requestAnimationFrame` would otherwise cap it at the display refresh, which is
    // the very cap being escaped), short enough that the page keeps answering - a tab
    // that stops responding while it burns CPU is indistinguishable from a dead one.
    const FF_TICK_BUDGET_MS: f64 = 250.0;
    let ff_to = fastforward_to();
    let ff_render_from = fastforward_render_from(ff_to);
    let mut was_fast = false;
    // Host-call totals at the end of the previous frame, so each frame can report its own.
    let (mut last_hc_calls, mut last_hc_ms) = browser_sched::host_call_totals();
    let (mut last_est_ms, mut last_est_n) = browser_sched::host_call_estimate();
    let mut last_fast_calls = browser_sched::fast_call_total();

    // How often the live loop repeats its status on the console. Slow by default, because
    // this is a progress heartbeat for a watcher, not a metric.
    //
    // `VITASLOP_BROWSER_HEARTBEAT_MS=0` makes it every frame, which is what a run that
    // DIES at a particular frame needs: the 5-second default reports the last frame before
    // the death, which can be hundreds short of it, and a cause hundreds of frames from
    // where you are looking is not findable.
    let console_status_ms: f64 = vitaslop_runtime::knobs::var("VITASLOP_BROWSER_HEARTBEAT_MS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(5_000.0);

    // >>> THE GAME'S OWN SAVE, WRITTEN OUT WHILE IT PLAYS.
    //
    // Checked once a tick and answered by ONE BOOL on a run that is not saving (see
    // `VitaState::game_data_dirty`), so a title that never writes pays a comparison per
    // frame and nothing else.
    //
    // The interval is a floor on how often the container is REBUILT, not a delay before
    // the first write: a title that saves and is closed a second later loses nothing,
    // because the page flushes on its way out too. What it bounds is a title that rewrites
    // its save every frame - an autosave in a menu loop is exactly that - turning every
    // frame into a zip.
    const SAVE_MIN_MS: f64 = 3_000.0;
    let mut last_save_at = f64::NEG_INFINITY;
    let mut saves = 0u32;
    let mut save_ms = 0.0f64;
    let mut save_bytes = 0usize;
    let mut save_error: Option<String> = None;

    let now = || perf.as_ref().map(|p| p.now()).unwrap_or(0.0);
    let mut acc = 0.0f64;
    // The wall time this tick's clamp of `acc` cut off. A frame that advanced game time the
    // guest RAN in that wall time - the catch-up after a slow present it ran on through
    // (`smp::late_present`) - is charged against it before the clamp applies again; spent
    // nowhere else, a plain stall's surplus is still dropped. MEASURED without it (a fighting
    // title's full fight, browser): after every long present the charge of the frames run
    // meanwhile floored `acc`, the loop held the guest back, and the speakers went dry 35-65 ms.
    let mut acc_clamped_off: f64;
    let mut last = now();
    let mut last_console = 0.0f64;
    // Whether this run was started with debug capture on (`VITASLOP_DEBUG_CAPTURE`). Read ONCE,
    // here: it decides whether the expensive instruments record for the whole run, and a run that
    // changed its own instrumentation part-way would publish two incomparable halves.
    let debug_capture = vitaslop_runtime::knobs::flag("VITASLOP_DEBUG_CAPTURE");
    // `VITASLOP_RTT_WRITEBACK_SYNC_MS` (DEFAULT 0 = OFF, see the last paragraph): after a present that copied render
    // targets back for the guest, yield until those copies land - at most this long - before
    // the next guest frame runs.
    //
    // MEASURED on the desktop browser: a baseball title washed out for a moment at an at-bat's camera cut
    // (`w24h` f12767) where native - whose writeback is synchronous - never does; the
    // asynchronous hand-over feeds the title's auto-exposure a probe two or more frames old,
    // and at a cut that is the previous camera's light. And on a device whose GPU runs far
    // behind (the phone read ~400 ms) the copies arrive later still, which is the wash-out
    // `VITASLOP_RTT_WRITEBACK_DELAY_MS=400` reproduces. Waiting keeps the queue as shallow as
    // the title's own reads require, which is what the console's guest does when it waits on
    // its GPU work. A title with no CPU-read target copies nothing and never waits.
    //
    // >>> OFF BY DEFAULT, BECAUSE THE A/B REFUTED THE FIRST HALF. `sync-on/off` (desktop
    // browser, one build): the wait cut the copies' age from ~50 ms to ~8 ms and cost 98% ->
    // 78% speed - and the at-bat wash appeared in BOTH arms (frame means 218,203,163 and
    // 220,204,165), so that transient is not writeback latency. What remains is the phone's
    // ~400 ms, which only a device run can say this fixes; this is the knob for that run.
    let writeback_sync_ms = vitaslop_runtime::knobs::var("VITASLOP_RTT_WRITEBACK_SYNC_MS")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .unwrap_or(0.0);
    let mut writeback_wait_ms = 0.0f64;
    if debug_capture {
        browser_sched::set_host_call_timing(true);
        vitaslop_runtime::vita::set_callsite_profiling(true);
        web_sys::console::log_1(&JsValue::from_str(
            "[perf] DEBUG CAPTURE is on: host calls are timed and profiled by NID. This costs \
             roughly a doubling of the guest frame cost - the ratios it reports are valid, the \
             absolute frame times are not.",
        ));
    }

    // Render-target write-backs taken after a present and held for the next flip - see
    // `writeback_at_flip`.
    let mut held_writebacks: Vec<(u32, u32, u32, Vec<u8>, vitaslop_runtime::capture::ColorSurface)> = Vec::new();
    // A render target the title reads on the CPU gets its pixels back through this - the copies
    // that landed, one or two frames behind the picture. See `RttWriteback`.
    macro_rules! apply_writebacks {
        ($writebacks:expr) => {{
            let writebacks = $writebacks;
            // Under SMP the guest workers are running: they PAUSE for the write, so no guest
            // store lands between the whole-region check and the bytes (see
            // `rtt_writeback::set_whole_region_guard` and `smp::SmpRun::pause_guest`).
            let paused = !writebacks.is_empty() && sched.smp().is_some();
            // Traced (`VITASLOP_SMP_TRACE`) as W0 spans: `X` waiting for the guest workers to
            // stop, `Y` the writes themselves - the two halves of the stop-the-world this costs.
            let t_pause = now();
            if paused {
                if let Some(s) = sched.smp_mut() {
                    s.pause_guest().await;
                }
            }
            let t_apply = now();
            for (addr, w, h, rgba, surface) in writebacks {
                // >>> NEVER WRITE INTO MEMORY THE GUEST HAS UNMAPPED.
                //
                // This write-back is ASYNCHRONOUS: the GPU copy is encoded on one frame and the
                // mapped bytes land one or two frames later (see `RttWriteback::RING`), and in
                // that window the destination can stop being a render target. `sceGxmUnmapMemory`
                // is the guest saying so in its own words, and a write into memory it has taken
                // back is a write into somebody else's data.
                //
                // >>> KEPT BECAUSE IT IS CORRECT AND PROVEN INERT, NOT BECAUSE IT IS PROVEN
                // >>> USEFUL. It was built first on the reading that the unmap is what happens
                // here, and that reading is REFUTED: on a football title it fires **0 times** and fixed
                // nothing. The corruption that kills that title at frame 1263 is a target the
                // guest RECYCLES without unmapping, which `apply_one`'s own fingerprint guard
                // catches instead.
                // The "is this memory ours" probe is read up front, so the two closures
                // borrow different things (the probe, and the core for the write).
                let mut probe = vec![0u8; vitaslop_runtime::rtt_writeback::probe_len(w, h, &surface)];
                if !sched.read_guest(addr, &mut probe) {
                    probe.clear();
                }
                vitaslop_runtime::rtt_writeback::apply_one(
                    addr,
                    w,
                    h,
                    &rgba,
                    &surface,
                    &mut |_, n| probe[..n.min(probe.len())].to_vec(),
                    &mut |a, b| sched.write_guest(a, b),
                );
            }
            if paused {
                if let Some(s) = sched.smp_mut() {
                    s.resume_guest();
                }
                smp::trace_w0(b'X', t_pause, t_apply);
                smp::trace_w0(b'Y', t_apply, now());
            }
        }};
    }

    'run: loop {
        // >>> THE HARD PAUSE, checked before anything is charged.
        //
        // While the page has paused the run (tab hidden, window blurred - see player.js and
        // `input::worker_set_paused`) no guest frame runs, nothing is presented and no game
        // time accrues: the accumulator is reset so the resume does not catch up the whole
        // absence in a burst. The loop still turns the event loop, which is what lets the
        // resume message arrive. Not during a fast-forward, which presents nothing anyway.
        if input::hard_paused() && sched.frames() >= ff_to {
            next_tick_in(50.0).await;
            last = now();
            acc = 0.0;
            continue 'run;
        }
        // How long until a frame is actually DUE: the accumulator carries what has already
        // accrued, so the wait is the rest of one frame's budget. Fast-forward asks for zero -
        // it is deliberately unpaced - and so does a machine that is behind, whose `acc` is
        // already at or over the budget. See [`next_tick_in`].
        let due_in = if sched.frames() < ff_to || unpaced { 0.0 } else { FRAME_MS - acc };
        last_asked_ms += due_in.max(0.0);
        let sleep_from = now();
        // Under SMP the guest workers are still running and this worker has to answer them
        // (and its own GPU callbacks) while it waits - see `smp::SmpRun::serve_for`.
        // Yielded time: under SMP `serve_for` counts its own waits (`smp::yielded_ms`), so only
        // the extra event-loop turn is added here - counting the whole span would count it twice.
        let yielded_here;
        if let Some(s) = sched.smp_mut() {
            // `M`: the pacer's serve-and-wait; `N`: the event-loop turn after it.
            let m0 = now();
            s.serve_for(due_in, Some(&mut playback)).await;
            let t_turn = now();
            last_serve_ms += t_turn - m0;
            smp::trace_w0(b'M', m0, t_turn);
            if due_in <= 0.0 {
                browser_sched::event_loop_turn().await;
            }
            smp::trace_w0(b'N', t_turn, now());
            yielded_here = now() - t_turn;
        } else {
            next_tick_in(due_in).await;
            yielded_here = now() - sleep_from;
        }
        let t = now();
        WORKER_YIELDED_MS.with(|y| y.set(y.get() + yielded_here.max(0.0)));
        // The pacing's own accounting, before `acc` is consumed by the frames below - see
        // the declarations. `due_in` is what was ASKED for and `t - sleep_from` what the
        // host gave, and the gap between them is the tick floor this loop cannot go under.
        ticks += 1;
        sleep_ms += t - sleep_from;
        sleep_asked_ms += due_in.max(0.0);
        tick_span_ms += t - last;
        let acc_raw = acc + (t - last);
        acc_at_tick_ms += acc_raw;
        if acc_raw >= MAX_CATCHUP_MS {
            saturated_ticks += 1;
        }
        acc = acc_raw.min(MAX_CATCHUP_MS);
        acc_clamped_off = (acc_raw - MAX_CATCHUP_MS).max(0.0);
        last = t;

        // Fast-forward while below the target frame: ignore the wall clock and run as
        // many frames as fit this tick's budget. Crossing the target hands the loop back
        // to real-time pacing and resets the meters, so the published rate describes
        // paced play and never the fast-forward.
        let fast = sched.frames() < ff_to;
        let ff_deadline = t + FF_TICK_BUDGET_MS;
        playback.fps.set_paused(fast);
        if fast {
            acc = FRAME_MS;
        } else if unpaced {
            // Due now, every tick - and never more than one frame of it (see above).
            acc = FRAME_MS;
        }
        if !fast && was_fast {
            cpu_ms = 0.0;
            cpu_frames = 0;
            // With the rest of the window: a fast-forward frame is unpaced and presents
            // nothing, so carrying its cost into the first paced window reports a spike that
            // belongs to a different regime entirely.
            worst_cpu = (0.0, 0, 0, 0);
            fuel_win = 0;
            hc_win_ms = 0.0;
            hc_win_est_ms = 0.0;
            hc_win_calls = 0;
            hc_win_samples = 0;
            render_ms = 0.0;
            presents = 0;
            acc = 0.0;
            // The movie decoder's counters describe PACED play only - see
            // `avcdec::reset_movie_counters`. A fast-forward never returns to the JS event
            // loop, so a callback-driven decoder cannot answer during one and its whole
            // backlog would otherwise be charged to the frames that follow.
            vitaslop_runtime::vita::avcdec::reset_movie_counters();
            frames_at_pace_start = sched.frames();
        }
        was_fast = fast;

        // >>> ONE GUEST FRAME PER TICK, AND THEREFORE ONE PRESENT PER GUEST FRAME.
        //
        // This tick presents at most the newest scene, so every frame beyond the first is a
        // picture computed and thrown away. The rule used to be "catch up freely unless the
        // last iteration overran its 16.7 ms budget", and it cost about half the frame rate
        // on every machine measured, INCLUDING ones with headroom.
        //
        // MEASURED here (headed Chrome, desktop GPU, one title's race, 452 draws):
        //   fps 31 shown of 60 run - 100% emulated speed, 48% of frames DISCARDED
        //   period 33.2 ms, of which slept 9.9 | 2.00 guest frames/tick, 1.00 presents/tick
        //   acc 37.4 ms at tick, 0 saturated
        // A guest frame was 11.8 ms and its present 2.4, so ONE of each is 14.2 ms inside a
        // 16.7 ms budget - the machine had headroom and was still showing half the frames.
        //
        // # Why the old rule produced that, and why no threshold fixes it
        // `acc` is a wall-clock accumulator: it says "33.2 ms passed, two frames are owed".
        // That is true, and it is true BECAUSE the tick ran two frames. The loop therefore has
        // a stable fixed point at every N: at N=2 it produces exactly 60 guest frames a second,
        // so `acc` never drains and nothing pushes it back to N=1. One hitch (the boot frame,
        // leaving the fast-forward) settles it into N=2 and it stays there for the whole run,
        // with `saturated` reading 0 the entire time - the old comment's "acc pins at the cap"
        // diagnosis describes a different failure from the one that actually happens.
        //
        // The degeneracy is the bug, so the fix is to remove the choice rather than to tune a
        // threshold: N=1 is the lowest fixed point and it is never worse. If a frame plus its
        // present fits in 16.7 ms, N=1 sustains full speed and N=2 is pure loss.
        //
        // If it does not fit, catching up cannot help either, and that is now MEASURED here
        // rather than argued - see below.
        //
        // >>> CATCH-UP WAS RE-TRIED, WITH A DEVICE'S NUMBERS, AND IT IS STILL WRONG. DO NOT
        // >>> RE-TRY IT A THIRD TIME.
        //
        // A phone reported `fps 39 (65% speed)` on this title's race with `acc` pinned at the
        // 67 ms ceiling, 17 of 30 ticks saturated - which reads exactly like a loop forbidden
        // to catch up, and the user's report ("my car simply can't catch up with the others")
        // is what 65% speed feels like from the inside. So N=2-while-saturated was written, and
        // then run against `VITASLOP_SLOW_FRAME_US=15000`, which reproduces that device's frame
        // cost on this desktop:
        //
        //   N=2  cpu 20.7 ms/frame | period 44.7 ms | 2.00 frames/tick, 1.00 presents/tick
        //        23 fps shown of 45 run, 75% speed, 30 of 30 ticks saturated
        //   N=1  cpu 20.7 ms/frame | period 22.4 ms | 1.00 frames/tick, 1.00 presents/tick
        //        44 fps shown of 45 run, 75% speed
        //
        // **The same 75%, at half the frame rate.** And the arithmetic says it will always come
        // out this way. With a guest frame costing C and a present costing R, a tick that runs N
        // frames and presents once takes `N*C + R`, so
        //
        //     speed  ~  N / (N*C + R)      rises with N, towards a ceiling of 1/C (proportional)
        //     fps    =  1 / (N*C + R)      falls with N, in proportion
        //
        // Every point of speed catch-up buys is bought by amortising ONE present over more
        // frames, so the most it can ever return is R/C - and it charges half the frame rate to
        // return it. Here R/C is 1.6/20.8: N=2 offered 2% of speed for 46% of the frame rate.
        // On a phone, where R is a much larger share (a device measured 7.6 ms of texture upload
        // inside a 19.2 ms encode), the offer improves to perhaps 15% for the same 46% - still
        // the wrong side of the trade, and now with a reason rather than a reading.
        //
        // The lever that actually moves speed is C and R themselves. There is no pacing rule
        // that makes a slow frame fast.
        //
        // Which also relocates the phone's missing speed. Its work was 10.2 ms against a 19.5 ms
        // period on the front end - it had 40% headroom and was still at 86% - so what it lost
        // was not frames it was forbidden to run, but time spent inside the tick's own wait.
        // That is what `slept` against `asked` on the PACING line now names, and what the
        // deadline walk in `next_tick_in` is for.
        //
        // MEASURED on a phone (PowerVR D-series, one title's main screen): 72.8 ms of guest CPU
        // per frame against a 13.2 ms render. Four frames per tick made that 4 presents/s while
        // the guest advanced at 14 - so skipping three presents bought 11% of guest speed and
        // cost three quarters of the frame rate the user could see. One frame per tick shows all
        // 14.
        //
        // What is given up: a machine that is momentarily behind no longer sprints to catch the
        // wall clock. It cannot - a sprint is only available to a machine with spare time, and
        // one with spare time does not need it. `acc` still carries the deficit (capped at
        // `MAX_CATCHUP_MS`) so the emulated clock does not silently lose the hitch.
        //
        // Fast-forward is exempt: it presents NOTHING by design, so there is no frame rate to
        // protect and running as many frames per tick as the budget allows is its entire job.
        let mut latest = None;
        let mut frames_this_tick = 0u32;
        // Named `_per_tick` because the run's own frame LIMIT is also called `max_frames` in
        // this scope, and shadowing it here would silently end the run at the first tick.
        let max_frames_per_tick = if fast { u32::MAX } else { 1 };
        while acc >= FRAME_MS && frames_this_tick < max_frames_per_tick {
            frames_this_tick += 1;
            // >>> WHAT A FRAME COSTS THE ACCUMULATOR IS THE EMULATED TIME IT ADVANCES, NOT
            // >>> ONE DISPLAY PERIOD. See where it is subtracted, below the run.
            let clock_before_us = { sched.host.lock().unwrap().state.now_us() };
            // Run to exactly one more display flip (the frame counter is cumulative
            // across calls, so `frames + 1` advances by a single frame).
            let target = sched.frames() + 1;
            let c0 = now();
            // Say what a long frame is DOING while it does it. A frame here can be
            // millions of scheduler rounds, and the status line otherwise reports the
            // last frame FINISHED - so a healthy grind and a hang print the same text for
            // minutes. The rate is also the only direct read on browser guest-CPU speed.
            let report_progress = {
                let report = report.clone();
                let perf = perf.clone();
                // >>> THROTTLED, AND THAT IS A MEASURED FIX, NOT TIDYING.
                //
                // `run_frames` calls this MANY TIMES INSIDE ONE FRAME, and it used to format a
                // string and emit it on every call. MEASURED with a V8 profile of the worker on
                // one title's live race: `alloc::fmt::format::format_inner` was 549 ms of a
                // 20.5 s sample - 4.3% of the busy worker - and 545 ms of that arrived through
                // THIS closure. Nothing else in the engine formatted measurably.
                //
                // The line exists to say what a LONG frame is doing while it does it, so that a
                // healthy grind and a hang do not print the same text for minutes. A healthy
                // 16 ms frame has nothing to say and should cost nothing to say it: the first
                // report is due only once a frame has already run past `PROGRESS_AFTER_MS`, and
                // then at most every `PROGRESS_EVERY_MS`. A frame that never completes still
                // reports, which is the whole point; a frame that completes normally is silent.
                //
                // The last-FINISHED-frame status line is emitted elsewhere and is untouched, so
                // the panel does not go stale during normal play.
                const PROGRESS_AFTER_MS: f64 = 50.0;
                const PROGRESS_EVERY_MS: f64 = 50.0;
                // Without `performance.now()` there is no clock to throttle on, so fall back to
                // the round count - never to "emit every call", which is the defect above.
                const PROGRESS_EVERY_ROUNDS: u64 = 200_000;
                let mut next_due_ms = c0 + PROGRESS_AFTER_MS;
                move |rounds: u64| {
                    let now_ms = perf.as_ref().map(|p| p.now()).unwrap_or(0.0);
                    let have_clock = now_ms > 0.0;
                    if have_clock {
                        if now_ms < next_due_ms {
                            return;
                        }
                        next_due_ms = now_ms + PROGRESS_EVERY_MS;
                    } else if !rounds.is_multiple_of(PROGRESS_EVERY_ROUNDS) {
                        return;
                    }
                    let elapsed = now_ms - c0;
                    let rate = if elapsed > 0.0 { rounds as f64 * 1000.0 / elapsed } else { 0.0 };
                    let line = format!(
                        "frame {target} in progress: {rounds} scheduler rounds in \
                         {:.0} ms ({rate:.0} rounds/s)",
                        elapsed
                    );
                    report.emit("status", &line);
                    // Under a per-frame heartbeat, say it on the console too. A frame that
                    // never COMPLETES emits no heartbeat at all, so without this the last
                    // thing a watcher sees is the previous frame finishing - and a frame
                    // that dies half way through looks identical to one that never started.
                    if console_status_ms == 0.0 && rounds.is_multiple_of(200_000) {
                        logging::note(&format!("[live] {line}"));
                    }
                }
            };
            smp::trace_w0(b'H', t, now());
            let report_step = sched.run_frames(
                target,
                PER_FRAME_ROUNDS,
                &mut { report_progress },
                Some(&mut playback),
            )
            .await;
            // >>> A SLOW DEVICE, ON THIS MACHINE (`VITASLOP_SLOW_FRAME_US`).
            //
            // Every pacing question here is a question about a machine that CANNOT hold 60, and
            // this desktop always can: a race frame costs 5.4 ms of a 16.7 ms budget, so the
            // accumulator never saturates and the whole behind-the-clock branch of this loop is
            // dead code locally. The answers therefore came from a phone, one panel dump at a
            // time, with the person holding it in the loop - and a pacing rule shipped on that
            // basis made the game run at 65% speed for a week.
            //
            // Chrome's own `Emulation.setCPUThrottlingRate` was tried first and does NOT reach a
            // dedicated worker: 4x throttling left `cpu 5.6 ms/frame` against an unthrottled
            // 5.4. This burns the time inside the frame's own measurement window instead, so it
            // lands in `cpu` exactly as guest work would and the pacing loop cannot tell the
            // difference. A phone measured ~20 ms a frame where this machine measures 5.4, so
            // `VITASLOP_SLOW_FRAME_US=15000` is roughly that device.
            //
            // It is a spin, deliberately: a sleep would return to the event loop and change the
            // very thing under test.
            // Not during a fast-forward: that runs unpaced and presents nothing, so slowing it
            // tests no pacing and only makes the run take longer to reach the part that does.
            if slow_frame_us > 0.0 && !fast {
                let until = now() + slow_frame_us / 1000.0;
                while now() < until {}
            }
            if let Some((f, ms)) = hitch_at
                && sched.frames() >= f
            {
                hitch_at = None;
                logging::note(&format!("[live] VITASLOP_HITCH_AT: spinning {ms} ms after frame {}", sched.frames()));
                let until = now() + ms;
                while now() < until {}
            }
            let c1 = now();

            // >>> A FRAME COSTS THE WALL-CLOCK BUDGET THE EMULATED TIME IT ADVANCED, AND ON A
            // >>> 30 Hz TITLE THAT IS TWO DISPLAY PERIODS, NOT ONE.
            //
            // This used to charge a flat `FRAME_MS` per frame, i.e. it paced ONE GUEST FLIP
            // per 16.7 ms of wall clock. That is only right for a title whose frame is one
            // display period. A title that waits for TWO vblanks a frame - the console's other
            // characteristic rate, and what this engine's own `pace_flip` models - advances
            // 33.3 ms of game clock per flip, so a flip every 16.7 ms ran it at TWICE real
            // time. MEASURED on a retail 30 fps sports title's opening, in the browser:
            // `fps 53 (177% speed)`, `2.04 display periods per displayed frame`, and audio
            // produced at the same 1.8x - `overrun 2,166,784` frames (45 s of sound the ring
            // could not take) beside `underrun 260,224`, which is heard as the hiccup it is.
            // Nothing on the guest side was wrong: the clock per frame was the whole number it
            // should be, and the loop simply ran that clock too fast against the wall.
            //
            // So the budget is spent in GAME TIME. `now_us` is the emulated clock, one frame
            // advances it by however many display periods the title's own limiter waits for,
            // and subtracting that keeps the emulated clock tracking the wall clock 1:1 at any
            // title frame rate - which is what `% speed` measures and what the audio ring is
            // filled at.
            //
            // The deficit is floored at the same `MAX_CATCHUP_MS` that caps the surplus: the
            // boot frame advances the clock by whole seconds, and without a floor the loop
            // would then sit idle for those seconds "waiting for the wall to catch up" with a
            // blank canvas. Neither direction is allowed to bank more than four frames.
            let advanced_ms = {
                let after = sched.host.lock().unwrap().state.now_us();
                // An OVERLAPPED parallel run (`smp::overlap`): the guest was already running
                // this frame during the last present, and is running the next one now, so the
                // clock around this call is not this frame's. Its own two flips are.
                // Several flips after a slow present the guest ran on through
                // (`smp::late_present`): all their game time, taken together.
                let flips = match sched.smp() {
                    Some(s) if smp::overlap() => s.frame_span_us(target - 1, sched.frames()),
                    _ => None,
                };
                flips.unwrap_or_else(|| after.saturating_sub(clock_before_us)) as f64 / 1000.0
            };
            // >>> THE FLOOR IS A LOAN, REPAID BY THE NEXT LONG FRAME.
            //
            // A frame that advanced less than one display period is charged a whole one, so a
            // flip that costs no game time cannot run the loop unbounded. But a title whose
            // per-frame advance JITTERS around one period (0.6, 1.5, 0.9 ... averaging 1.07) was
            // charged the floor on every short frame and the full amount on every long one -
            // more game time than the clock actually moved, so the loop held the guest for wall
            // time the game never used. MEASURED on the phone (a baseball title's menus, 032): this loop's own
            // line read 101% speed while the clock ran 92% of the wall and the audio ring (paced
            // on that clock) underran 9.5% - the menu music hiccups. The overcharge is banked
            // (bounded by four frames) and refunded out of the frames that advance more than a
            // period, so over any stretch the charge is the clock's own advance.
            // `VITASLOP_PACE_REFUND=0` is the arm back.
            // >>> THE WALL FLOOR'S GAIN IS NOT CHARGED - the wall that bought it is already in
            // `acc`. When the guest is slower than real time the floor pulls the clock up to the
            // wall; charging that pull as game time counted the same wall twice, and after any
            // slow stretch (whose surplus `acc` had already dropped at its cap) the loop held
            // the whole guest at the gate: MEASURED on the phone (a baseball title's pitches, 052) 56-84 ms
            // holds, 16 in 4.7 s, a fifth of the wall with nothing running. Only the clock the
            // guest advanced by itself (quanta, idle jumps) is charged.
            // `VITASLOP_PACE_FLOOR_FREE=0` is the arm back.
            clock_adv_ms += advanced_ms;
            let advanced_ms = if pace_floor_free() {
                let f = sched.host.lock().unwrap().state.clock_from_wall_us();
                let gain_ms = f.saturating_sub(floor_seen_us) as f64 / 1000.0;
                floor_seen_us = f;
                (advanced_ms - gain_ms).max(0.0)
            } else {
                advanced_ms
            };
            let charge = if pace_refund() {
                let mut c = advanced_ms;
                let give = pace_debt.min((c - FRAME_MS).max(0.0));
                c -= give;
                pace_debt -= give;
                if c < FRAME_MS {
                    pace_debt = (pace_debt + FRAME_MS - c).min(MAX_CATCHUP_MS);
                    c = FRAME_MS;
                }
                c
            } else {
                advanced_ms.max(FRAME_MS)
            };
            charged_ms += charge;
            acc = (acc + std::mem::take(&mut acc_clamped_off) - charge).clamp(-MAX_CATCHUP_MS, MAX_CATCHUP_MS);

            // Take the scene presented this frame and drop the rest (render-to-texture
            // intermediates); clearing the per-frame capture vectors bounds the capture's
            // memory during a long run (they exist only for post-mortem debugging).
            // Take the WHOLE frame, not its last scene. See `Playback::present`: a race
            // frame is a chain of offscreen passes feeding a composite, and the composite
            // alone is a HUD over black. Draining is still what bounds memory - each
            // scene holds a snapshot of every draw's vertex window - so nothing is
            // retained across frames here, only within one.
            // The async flip resolve reads the flipped frame's geometry now, before the take
            // (which leaves any scene still pending for the NEXT frame). See `SmpRun::resolve_flipped`.
            // The write-backs held since the last present, plus any copy that landed since, go in
            // HERE - the guest just flipped, so the pause lands where its render thread waits for
            // the next vblank anyway. See `writeback_at_flip`.
            if sched.smp().is_some() && writeback_at_flip() {
                let mut wb = std::mem::take(&mut held_writebacks);
                wb.extend(playback.take_writebacks());
                apply_writebacks!(wb);
            }
            if smp_overlap && let Some(s) = sched.smp() {
                s.resolve_flipped();
            }
            let t_take = now();
            let frame_scenes = {
                let mut host = sched.host.lock().unwrap();
                let cap = &mut host.state.capture;
                // THROUGH the capture, not around it: a raw `mem::take` here walks the
                // frame's scenes past the determinism fold, and the run then reports the
                // EMPTY-fold hash as though it were a real one. See `Capture::take_frame_scenes`.
                // `VITASLOP_FRAME_DIGEST=<frame>`: at ONE frame, a digest per scene, printed
                // BEFORE the drain - after it there are no scenes left to describe. The
                // desktop headless runner prints the same line, so the two logs diff.
                if frame_digest_at == Some(sched.frames()) {
                    // `VITASLOP_FRAME_DIGEST=<frame>:<draw>` also dumps that draw's vertex
                    // FLOATS - the end of the bisect, where the question stops being "which
                    // draw" and becomes "which number". See `Capture::draw_vertex_floats`.
                    let want_draw: Option<usize> = vitaslop_runtime::knobs::var("VITASLOP_FRAME_DIGEST")
                        .ok()
                        .and_then(|v| v.split(':').nth(1).and_then(|d| d.trim().parse().ok()));
                    let shapes = cap.frame_scene_shapes();
                    let d: Vec<String> = cap
                        .frame_scene_digests()
                        .iter()
                        .zip(shapes.iter())
                        .map(|(h, (n, a, fmt))| format!("{h:#018x}/draws={n}/surf={a:#x}:{fmt}"))
                        .collect();
                    web_sys::console::log_1(&JsValue::from_str(&format!(
                        "framedigest f{} [{}]",
                        sched.frames(),
                        d.join(" ")
                    )));
                    // ...and the LAST held scene draw by draw - which DRAW of the pass,
                    // and which of its three inputs. See `Capture::scene_draw_digests`.
                    let last = d.len().saturating_sub(1);
                    if let Some(di) = want_draw {
                        if let Some((lanes, hs)) = cap.draw_lane_hashes(last, di) {
                            let l: Vec<String> = hs
                                .iter()
                                .enumerate()
                                .map(|(i, h)| format!("{i}:{h:#010x}"))
                                .collect();
                            web_sys::console::log_1(&JsValue::from_str(&format!(
                                "lanehash f{} s{last} d{di} lanes={lanes} {}",
                                sched.frames(),
                                l.join(" ")
                            )));
                        }
                        if let Some((stride, len, vals)) = cap.draw_vertex_floats(last, di, 64) {
                            web_sys::console::log_1(&JsValue::from_str(&format!(
                                "drawbytes f{} s{last} d{di} stride={stride} len={len} {vals:?}",
                                sched.frames()
                            )));
                        }
                    }
                    if let Some(draws) = cap.scene_draw_digests(last) {
                        for (i, (hv, hc, hi, hu, nu)) in draws.iter().enumerate() {
                            web_sys::console::log_1(&JsValue::from_str(&format!(
                                "drawdigest f{} s{last} d{i} verts={hv:#018x} vertsNaNc={hc:#018x} idx={hi:#018x} unis={hu:#018x} nunis={nu}",
                                sched.frames()
                            )));
                        }
                    }
                }
                // Overlapped (`smp::overlap`): the next frame's scenes may already be arriving,
                // so only this frame's - the ones before its flip - are taken. After a slow
                // present the guest ran on through (`smp::late_present`), every frame it made
                // since, in order, and the newest is shown.
                let taken = sched.frames().saturating_sub(target - 1).max(1) as usize;
                let front_pending = cap.scenes.iter().take_while(|s| s.deferred_id != 0).count();
                let scenes = if smp_overlap { cap.take_scenes_through_flips(taken) } else { cap.take_frame_scenes() };
                note_take(sched.frames(), taken, scenes.len(), front_pending, cap.scenes.len());
                cap.trace.clear();
                cap.trace_thid.clear();
                // >>> TAKEN, NOT DISCARDED. These are the buffers the guest FLIPPED while this
                // frame's scenes were being captured, which is its own statement of what a
                // display buffer is - the renderer uses it to recognise a frame whose scenes
                // straddle a flip, where "the display is the last scene's target" drops a whole
                // pass. See `GxmRenderer::set_presented`.
                let presents = std::mem::take(&mut cap.presents);
                (scenes, presents)
            };
            if sched.smp().is_some() {
                smp::trace_w0(b'K', t_take, now());
            }
            let (frame_scenes, frame_presents) = frame_scenes;
            if !frame_scenes.is_empty() {
                display_addrs.extend(frame_presents.iter().copied());
                // The frame this replaces was never presented: keep its offscreen renders.
                if let Some((old, _)) = latest.take() {
                    carry_unpresented(&mut carried, old, &display_addrs);
                }
                supersede_carried(&mut carried, &frame_scenes);
                latest = Some((frame_scenes, frame_presents));
            }

            let frames = sched.frames();
            mem_find_at(&sched, frames);
            // A playbook's per-present step: resume its VM, which lives in this worker.
            {
                let guest_us = sched.host.lock().unwrap().state.guest_mono_us();
                playbook::on_present(frames, guest_us);
            }
            let t_eval = now();
            {
                // >>> THE RUNNING SIGNATURE, the browser half of the desktop's
                // `VITASLOP_SIGNATURE_EVERY`.
                //
                // Two engines that disagree at the END disagree from some FIRST frame onward,
                // and the end-of-run number cannot say which. The desktop has printed this for
                // a while; without the same line here a browser-only divergence can only be
                // bisected by re-running the pair, which on this title is half an hour a
                // halving. Same text (`sigtrace f<frame> <hash>`) so the two logs diff directly.
                //
                // Inert unless a signature is actually being folded: `Capture::signature`
                // refuses a partial hash, and printing a number nothing folded is how an EMPTY
                // fold (the FNV basis) gets read as a DIFFERENT fold.
                if want_sig && sig_every > 0 && frames.is_multiple_of(sig_every) {
                    // The COUNTS ride along with the hash - see `Capture::stream_counts` for
                    // why a differing signature is only half an answer without them.
                    let (sig, scenes, egress, calls) = {
                        let host = sched.host.lock().unwrap();
                        let (sc, eg, ca) = host.state.capture.stream_counts();
                        (host.state.capture.signature(), sc, eg, ca)
                    };
                    web_sys::console::log_1(&JsValue::from_str(&format!(
                        "sigtrace f{frames} {sig:#018x} scenes={scenes} egress={egress} calls={calls}"
                    )));
                }
            }
            if sched.smp().is_some() {
                smp::trace_w0(b'E', t_eval, now());
            }
            if frames > WARMUP_FRAMES {
                cpu_ms += c1 - c0;
                cpu_frames += 1;
                // Fuel is CUMULATIVE, so the frame's own figure is a delta. One read a frame.
                let fuel_now = sched.fuel_report().0;
                let fuel_frame = fuel_now.saturating_sub(fuel_prev);
                fuel_prev = fuel_now;
                fuel_win += fuel_frame;
                if c1 - c0 > worst_cpu.0 {
                    // `last_hc_calls` still holds the PREVIOUS frame's total here - it is
                    // updated below - so this difference is this frame's own call count.
                    let calls = browser_sched::host_call_totals().0 - last_hc_calls;
                    worst_cpu = (c1 - c0, fuel_frame, calls, frames);
                }
            }
            // The per-frame split, in the one line that is always visible. "This frame
            // took 900 ms" cannot be acted on; "900 ms, of which 40,000 host calls took
            // 870" names the half to fix and rules out the other.
            let (hc_calls, hc_ms) = browser_sched::host_call_totals();
            let frame_calls = hc_calls - last_hc_calls;
            let frame_hc_ms = hc_ms - last_hc_ms;
            last_hc_calls = hc_calls;
            last_hc_ms = hc_ms;
            let fast_calls = browser_sched::fast_call_total();
            let frame_fast = fast_calls - last_fast_calls;
            last_fast_calls = fast_calls;
            // >>> AND WHAT THE CALLS COST, WHICH THE COUNT CANNOT SAY.
            //
            // With full timing off - which is every run nobody is deliberately profiling -
            // `frame_hc_ms` is 0, and this line then reports a count with no price beside it.
            // That empty slot is the split of `cpu` into the guest's own translated code and
            // OUR host calls, which is the fork every performance decision here turns on; taken
            // from a DESKTOP profile and extrapolated instead, it has now failed to predict a
            // device result twice. `host_call_estimate` fills it for about 24 clock reads a
            // frame. Marked `~` because it is a sample, carrying the sample count so a thin
            // window is visibly thin, and stood down entirely when the real figure is measured.
            let (est_ms, est_n) = browser_sched::host_call_estimate();
            let frame_est_ms = est_ms - last_est_ms;
            let est_samples = est_n - last_est_n;
            last_est_ms = est_ms;
            last_est_n = est_n;
            // Into the window `cpu_ms` is measured over - the same frames, so the share the
            // panel prints is one window's split and not two windows compared.
            if frames > WARMUP_FRAMES {
                hc_win_ms += frame_hc_ms;
                hc_win_est_ms += frame_est_ms;
                hc_win_calls += frame_calls;
                hc_win_samples += est_samples;
            }
            // The run's slowest frames, kept as they happen - see `slowest`. Counted from the
            // FIRST frame, warmup included: the boot frame is the whole point of the list, and
            // it is the one every other counter on this page deliberately excludes.
            frames_total += 1;
            // The rate meter counts presents; tell it about the flips too, so the speed it
            // publishes is the emulated one. See `FpsMeter::note_guest_frames`.
            playback.fps.note_guest_frames(1);
            // ...and the emulated clock, which is what the SPEED percentage is made of - see
            // `FpsMeter::note_clock`.
            let clock_now_us = sched.host.lock().unwrap().state.now_us();
            playback.fps.note_clock(clock_now_us);
            {
                let done_ms = now();
                if frames > WARMUP_FRAMES && last_frame_done_ms > 0.0 && !fast {
                    let wall = done_ms - last_frame_done_ms;
                    let emu = clock_now_us.saturating_sub(last_frame_clock_us) as f64 / 1000.0;
                    let deficit = wall - emu - last_asked_ms;
                    if deficit > 0.0 {
                        deficit_total_ms += deficit;
                        deficit_frames += 1;
                    }
                    // The contents are only formatted for a frame that makes the list.
                    let busy_now: Vec<u64> = sched.smp().map(|s| s.worker_busy_us()).unwrap_or_default();
                    let makes_list = deficit_worst.len() < SLOWEST_KEPT || deficit > deficit_worst[0].1;
                    let span = playback.take_present_span();
                    let contents = if makes_list {
                        format!(
                            "{}| present build {:.0} pipes {:.0} acquire {:.0} encode {:.0} submit {:.0}",
                            frame_contents(&frame_mark, &busy_prev, &busy_now),
                            span[0],
                            span[1],
                            span[2],
                            span[3],
                            span[4]
                        )
                    } else {
                        String::new()
                    };
                    busy_prev = busy_now;
                    let e = (frames, deficit, wall, c1 - c0, last_present_ms, last_present_shown, last_serve_ms, contents);
                    if deficit_worst.len() < SLOWEST_KEPT {
                        deficit_worst.push(e);
                        deficit_worst.sort_by(|a, b| a.1.total_cmp(&b.1));
                    } else if deficit > deficit_worst[0].1 {
                        deficit_worst[0] = e;
                        deficit_worst.sort_by(|a, b| a.1.total_cmp(&b.1));
                    }
                }
                last_frame_done_ms = done_ms;
                last_frame_clock_us = clock_now_us;
                frame_mark = StallMark::now();
                if frames <= WARMUP_FRAMES || fast {
                    busy_prev = sched.smp().map(|s| s.worker_busy_us()).unwrap_or_default();
                }
                if frames <= WARMUP_FRAMES || fast {
                    playback.take_present_span();
                }
                last_present_ms = 0.0;
                last_present_shown = true;
                last_serve_ms = 0.0;
                last_asked_ms = 0.0;
            }
            if slowest.len() < SLOWEST_KEPT {
                slowest.push((frames, c1 - c0, frame_calls));
                slowest.sort_by(|a, b| a.1.total_cmp(&b.1));
            } else if c1 - c0 > slowest[0].1 {
                slowest[0] = (frames, c1 - c0, frame_calls);
                slowest.sort_by(|a, b| a.1.total_cmp(&b.1));
            }
            let status = format!(
                "frame {frames}{} (live via WebGPU) | {:.0} ms, {frame_calls} host calls \
                 ({frame_fast} through the non-suspending trap, {}) | \
                 {report_step:?}",
                if fast { format!(" fast-forwarding to {ff_to}") } else { String::new() },
                c1 - c0,
                if frame_hc_ms > 0.0 {
                    format!("{frame_hc_ms:.1} ms, every call timed")
                } else if est_samples > 0 {
                    format!("~{frame_est_ms:.1} ms, estimated from {est_samples} timed of them")
                } else {
                    "no timing this frame".to_string()
                },
            );
            report.emit("status", &status);
            // Also say it on the CONSOLE, slowly.
            //
            // The status element is the right place for a human watching the page, and
            // the wrong place for anything else to read: it lives on the MAIN thread, and
            // a harness asking for its text needs that thread to answer. During a long
            // fast-forward it does not answer reliably, so a run that was perfectly
            // healthy reported as "could not read #status" for as long as it lasted.
            // A console line is pushed, not polled, and reaches a watcher whatever the
            // main thread is doing.
            let t_now = now();
            if t_now - last_console >= console_status_ms {
                last_console = t_now;
                // With the emulator's OWN heap size. A worker that grows until it is
                // killed says nothing about WHERE it grew, and the two answers need
                // opposite fixes: a climbing wasm heap is a Rust-side leak, a flat one
                // with a climbing process is GPU or JS. Chrome's per-process number
                // cannot separate them and the kill leaves no other evidence.
                // With the emulator's own heap size AND the JSPI stack accounting.
                //
                // A worker that grows until it is killed says nothing about WHERE it grew,
                // and the answers need opposite fixes. The wasm heap separates a Rust-side
                // leak from a JS/engine-side one. The stack counters separate the JS-side
                // case further: a JSPI stack is the biggest single allocation this
                // scheduler makes, an ABANDONED one can never be reclaimed, and a
                // per-frame process growth divided by a per-frame count is the per-item
                // cost that names the culprit. Chrome's per-process number cannot separate
                // any of these and the kill leaves no other evidence.
                let (susp, starts, abandoned, released) = browser_sched::stack_stats();
                let (live_threads, finished_threads) = sched.thread_census();
                // The GAME CLOCK and the quanta that advanced it.
                //
                // The single most important cross-engine number, and it had no readout at
                // all. With `VITASLOP_FRAME_TOPUP=0` the game clock advances ONLY through
                // `charge_cpu_quantum`, once per scheduler quantum - so the clock rate is
                // quanta-per-frame times a constant, and a quantum is only comparable
                // across engines if both count the same unit of guest work. Both now
                // count executed wasm instructions (native through wasmtime's fuel, the
                // browser through `emit_block_charge`), but when the browser counted HOST
                // CALLS instead its clock ran 5.1x slow. A title waiting a fixed number of
                // SECONDS then waits a different number of FRAMES on each engine, and
                // nothing about that is visible from the frame counter, which is the only
                // thing both engines were reporting.
                let (quanta, flips, clock_us, clk_q, clk_idle) = {
                    let host = sched.host.lock().unwrap();
                    let (q, f) = host.state.quantum_flip_counts();
                    let (from_q, _from_topup, from_idle) = host.state.clock_sources();
                    (q, f, host.state.now_us(), from_q, from_idle)
                };
                let (preempts, on_fuel) = browser_sched::preemption_stats();
                let (stop_q, stop_b, stop_f) = browser_sched::stop_split();
                // Instances INSTANTIATED against instances reused from the pool. A title
                // that creates a guest thread per frame instantiates the whole transpiled
                // module per frame without the pool, and each instance is a funcref table
                // with an entry per translated function - which is what killed the
                // renderer at frame 22. `created` going flat while `reused` climbs is the
                // only evidence that the pool is doing its job.
                let (inst_new, _pooled, inst_reused) = browser_sched::instance_stats();
                // The FUEL the scheduler actually billed, next to the preemption count that is
                // supposed to be proportional to it. A preemption fires when the emitted counter
                // reaches `fuel_interval()`, so `fuel / on_fuel` must sit near that interval;
                // when it collapses, the preemptions are firing on a counter that is not
                // tracking work and each one costs a full JSPI suspend for nothing. Nothing else
                // on this line can tell "this frame did an enormous amount of guest work" apart
                // from "this frame suspended thousands of times and did none", and those are
                // opposite bugs.
                // Vblank wait loops parked rather than spun through. On the running line
                // because that is the one a phone run is read from, and because a title
                // whose spin guard never fires and a build where it is switched off look
                // identical from every other number here.
                let vparks = vitaslop_runtime::host::vblank_spin_parks();
                let (fuel_total, fuel_samples, fuel_max) = sched.fuel_report();
                let (raw_last, raw_min) = browser_sched::raw_fuel_stats();
                let (unbilled_none, unbilled_idle) = sched.unbilled_report();
                // What the `delay(0)` yield elision did. On the running line because this is
                // the engine where a suspend is a JSPI round trip, and because a guard that
                // never fires and a build where it is switched off look identical otherwise.
                let (yield_elided, yield_taken) = vitaslop_runtime::host::yield_report();
                logging::note(&format!(
                    "[live] {status} | clock {:.2}s over {flips} flips ({quanta} quanta, \
                     {:.1} us/frame; {:.2}s quanta + {:.2}s idle) \
                     | preempt {preempts} ({on_fuel} on fuel, {vparks} vblank spins PARKED) \
                     | fuel {fuel_total} over {fuel_samples} (max {fuel_max}, \
                     raw {raw_last}/min {raw_min}, unbilled {unbilled_none}+{unbilled_idle})                      | yields {yield_elided} host-elided (inline elides uncounted) / {yield_taken} suspended                      | wasm heap {} MB \
                     | jspi {susp} susp ({stop_q} quantum / {stop_b} blocked / {stop_f} flip), \
                     {starts} stacks, {abandoned} abandoned, \
                     {released} released | instances {inst_new} new, {inst_reused} reused \
                     | threads {live_threads} live, {finished_threads} finished \
                     | texture working set {} MB | {last_perf}",
                    clock_us as f64 / 1e6,
                    if flips > 0 { clock_us as f64 / flips as f64 } else { 0.0 },
                    clk_q as f64 / 1e6,
                    clk_idle as f64 / 1e6,
                    wasm_heap_mb(),
                    vitaslop_platform::gpu::texture_working_set_bytes() / (1024 * 1024)
                ));
            }
            // Keep spending this tick's budget while the fast-forward target is still
            // ahead; otherwise fall out and let the wall clock pace the next frame.
            if fast && now() < ff_deadline && sched.frames() < ff_to {
                acc = FRAME_MS;
            }
            match report_step {
                // Reached the next flip and still within budget: keep going.
                RunReport::FramesReached(n) if n < max_frames => {}
                // Hit the frame budget, or the run finished / deadlocked / trapped.
                _ => {
                    // The last word on the run, past the rate limit: the frame it ended
                    // at and why. A limiter that dropped THIS would leave the page
                    // showing a stale mid-run line forever, which is indistinguishable
                    // from a hang.
                    report.emit_final(
                        "status",
                        &format!("frame {frames} ENDED (live via WebGPU) | {report_step:?}"),
                    );
                    // What the title printed to its debug console (`sceClibPrintf`), the
                    // tail of it: a title's own log line is often the one that names what it
                    // was doing when it stopped, and a homebrew test's whole verdict is there.
                    {
                        let host = sched.host.lock().unwrap();
                        let out = &host.state.capture.stdout;
                        if !out.is_empty() {
                            let tail = &out[out.len().saturating_sub(GUEST_CONSOLE_TAIL)..];
                            report.emit_final(
                                "guest-console",
                                &format!(
                                    "guest console ({} bytes printed{}):\n{}",
                                    out.len(),
                                    if tail.len() < out.len() { ", the last part" } else { "" },
                                    String::from_utf8_lossy(tail)
                                ),
                            );
                        }
                    }
                    // >>> A GUEST TRAP IS A FATAL OUTCOME AND BELONGS IN THE FATAL BOX.
                    // It is not a Rust panic, so the panic hook never sees it, and the
                    // status line it lands on is rebuilt away by the next panel refresh.
                    // On the device that meant a full guest fault - backtrace and all -
                    // showed up only in the status text and had to be copied out by hand.
                    // The wasm indices in that backtrace are named here too: on their own
                    // they are module numbers nobody holding a phone can resolve.
                    if let RunReport::Error(why) = &report_step {
                        crate::logging::report_fatal(&format!(
                            "GUEST FAULT at frame {frames} - the run is over.\n{}",
                            browser_sched::name_guest_frames(why)
                        ));
                    }
                    logging::note(&format!(
                        "live run ended at frame {frames}: {report_step:?}"
                    ));
                    // A playbook the run outlived reports what it did before the run ended.
                    playbook::finish_now();
                    // The speakers' silence from here is the run being over, not the
                    // emulator falling behind - see `audio::mark_run_ended`.
                    audio::mark_run_ended();
                    // >>> A PROCESS REPLACEMENT (`sceAppMgrLoadExec` of this app's own
                    // executable): the page reboots the emulator with it as the main
                    // executable (`VITASLOP_MAIN_EXEC`, see `with_main_exec`). This note is the
                    // whole protocol - pages match its `[exec] ` prefix.
                    // Straight to the console, not through `logging::note`, which prints only
                    // under `VITASLOP_CONSOLE`: worker.js forwards this prefix to the page on
                    // every run, and a player without the knob would otherwise never reboot.
                    if let Some(path) = sched.host.lock().unwrap().state.exec_request.take() {
                        web_sys::console::log_1(&JsValue::from_str(&format!("[exec] {path}")));
                    }
                    // >>> ANOTHER TITLE STARTED (`sceAppMgrLaunchAppBy*`): the page plays that one.
                    // The same kind of note: the title id, then what the title is started with
                    // (which comes back as `VITASLOP_APP_PARAM`).
                    if let Some(l) = sched.host.lock().unwrap().state.take_launch_request() {
                        web_sys::console::log_1(&JsValue::from_str(&format!("[launch] {} {}", l.title_id, l.param)));
                    }
                    // The run's determinism signature, when one was folded - the number two runs
                    // of the same input must agree on.
                    if want_sig {
                        let sig = sched.host.lock().unwrap().state.capture.signature();
                        web_sys::console::log_1(&JsValue::from_str(&format!("[signature] f{frames} {sig:#018x}")));
                    }
                    if let Some(scene) = &latest {
                        let display = sched.host.lock().unwrap().state.display_size();
                        // The run is already ending on the line below, so this last frame's
                        // outcome changes nothing - but `present` reports a lost device itself
                        // before returning, so nothing is swallowed by ignoring it here.
                        let _ = playback.present(&scene.0, display, &scene.1).await;
                    }
                    break 'run;
                }
            }
        }

        // What this tick actually ran, counted at the one place that knows - see the
        // declarations for why this is not derived from the per-frame counters.
        tick_frames += frames_this_tick as u64;
        tick_frames_max = tick_frames_max.max(frames_this_tick);
        if frames_this_tick == 0 {
            idle_ticks += 1;
        }

        // Present at most one (the newest) frame per tick, and fold its render time into
        // the rolling perf report.
        //
        // >>> WRITE THE SAVE OUT, IF THE GUEST CHANGED IT.
        //
        // Here rather than inside the frame loop: this is a point where no lock is held and
        // the guest is between frames, so the export sees a filesystem no host call is
        // half-way through changing. Skipped during a fast-forward, which is not play and
        // whose whole point is to reach a later frame quickly.
        if let Some(p) = persist.as_ref().filter(|p| p.save.is_some() && !fast)
            && t - last_save_at >= SAVE_MIN_MS {
                let dirty = { sched.host.lock().unwrap().state.game_data_dirty() };
                if dirty {
                    last_save_at = t;
                    let s0 = now();
                    let bytes = {
                        let mut host = sched.host.lock().unwrap();
                        let zip = host.state.game_data().to_zip(&p.title);
                        // Cleared once the bytes EXIST, not once JS has stored them: the flag
                        // records that the guest changed something, and this container now
                        // holds that change whatever happens to it downstream.
                        host.state.clear_game_data_dirty();
                        zip
                    };
                    let arr = js_sys::Uint8Array::from(&bytes[..]);
                    match p.save.as_ref().expect("filtered above").call1(&JsValue::UNDEFINED, &arr) {
                        Ok(_) => {
                            saves += 1;
                            save_bytes = bytes.len();
                            save_ms += now() - s0;
                        }
                        // A storage failure is the one thing in this loop the user MUST be
                        // told about - it is their progress - and it is otherwise completely
                        // silent (a full quota, an evicted origin). It goes to the panel as
                        // well as the console, because a phone has no console.
                        Err(e) => {
                            let text = e.as_string().unwrap_or_else(|| format!("{e:?}"));
                            tracing::error!(
                                target: "vitaslop::gamedata",
                                error = %text,
                                "THIS TITLE'S SAVE COULD NOT BE WRITTEN TO THIS BROWSER'S \
                                 STORAGE. Play continues, but progress from here will be \
                                 lost when the tab closes."
                            );
                            save_error = Some(text);
                        }
                    }
                }
            }

        // NOT while fast-forwarding: nobody is watching a fast-forward, and every present
        // is a full GXM->WebGPU encode of a scene that is discarded a moment later. It is
        // pure cost on the one path whose entire purpose is to reach a later frame
        // quickly.
        //
        // >>> "THE SCREENSHOT IS UNAFFECTED" IS FALSE FOR A TITLE THAT PAINTS A TARGET AND
        // >>> SAMPLES IT LATER, AND THE DESKTOP ALREADY KNEW THIS.
        //
        // RENDER HISTORY IS STATE. A render target is guest memory the GPU wrote, so a pass
        // sampling one the run never rendered falls through to decoding the guest bytes -
        // which are zero - and multiplies its whole output by nothing
        // [[vitaslop-a-render-target-reads-empty-in-guest-memory]]. MEASURED on a football title
        // fast-forwarded to 3400: every sideline character shades to rgb(18,19,19), and the
        // per-draw chain trace shows **2,046 draws a frame** sampling `0x95880100` (the
        // title's 960x544 world shadow/AO map, a scene colour surface) with NO residency
        // mark at all, plus 159 sampling its 128x128 environment cube. Both are painted
        // once, long before the window.
        //
        // This is the same defect `VITASLOP_HEADLESS_RENDER_FROM` was added to the desktop
        // headless rig for (a baseball title's blown-out players, a 128x128 ambient probe atlas
        // painted at a screen transition) - and the browser, which is the engine the
        // pictures are actually judged on, had no equivalent. `VITASLOP_BROWSER_RENDER_FROM`
        // is it: frames from there on are RENDERED even though the loop is still unpaced, so
        // a fast-forward that stops short of the window still leaves the render state the
        // window needs. Default = the fast-forward target, i.e. exactly the old behaviour.
        if fast && sched.frames() < ff_render_from {
            if carry_unpresented_on()
                && let Some((old, _)) = latest.take() {
                    carry_unpresented(&mut carried, old, &display_addrs);
                }
            latest = None;
        }
        if let Some((mut frame, flips)) = latest {
            // Carried renders go FIRST: they were captured on earlier frames than this one.
            if !carried.is_empty() {
                let mut all = std::mem::take(&mut carried);
                all.append(&mut frame);
                frame = all;
            }
            let scene = (frame, flips);
            // >>> A GUEST PARKED AT ITS GPU WAIT GOES BEFORE THE PRESENT - see `early_grace_ms`.
            if let Some(g) = early_grace_ms()
                && let Some(s) = sched.smp_mut()
            {
                let g0 = now();
                s.serve_for(g, Some(&mut playback)).await;
                last_serve_ms += now() - g0;
            }
            let r0 = now();
            let (display, ime_open) = {
                let st = &sched.host.lock().unwrap().state;
                (st.display_size(), st.ime.is_open())
            };
            ime_panel_changed(ime_open);
            // >>> A RENDERER THAT CANNOT DRAW ENDS THE RUN HERE.
            //
            // The alternative is what this used to do: keep executing the guest, keep
            // capturing scenes, keep encoding command buffers, at full cost, against a canvas
            // that will never change again. The fatal text goes to the copyable box a device
            // report is taken from, because the one thing a black screen cannot do is say why
            // it is black [[vitaslop-fast-fail-no-silent-success]].
            // NOT `presents` - that name is already a running counter in this scope, and
            // shadowing it here silently retyped it.
            let (scene, flips) = scene;
            let stall_mark = StallMark::now();
            // The guest runs on through a slow present (a pipeline compile it waits for)
            // instead of freezing with its sound - see `smp::late_present`.
            if let Some(s) = sched.smp() {
                s.late_begin();
            }
            // What the guest did WHILE this present ran - the game time it moved, the sound it
            // made, how long the speakers went dry - named on a slow one.
            // And what the capture retired of the frames it ran on (`Capture::retire_counts`):
            // the scenes the NEXT present will not have to draw.
            let around = |sched: &browser_sched::BrowserSched| {
                let st = &sched.host.lock().unwrap().state;
                (
                    st.now_us(),
                    st.audio_produced_seconds(),
                    audio::ring_underrun_frames().unwrap_or(0),
                    st.capture.retire_counts,
                )
            };
            let around0 = around(&sched);
            vitaslop_platform::gpu::set_guest_frame(sched.frames());
            let outcome = playback.present(&scene, display, &flips).await;
            if let Some(s) = sched.smp() {
                s.late_end();
            }
            let present_wall_ms = now() - r0;
            note_audio_gaps(sched.frames());
            if present_wall_ms > 100.0 {
                let around1 = around(&sched);
                let (ra, rb) = (around0.3, around1.3);
                logging::note(&format!(
                    "[late] f{} present {present_wall_ms:.0} ms of {} scene(s): game {} ms, sound made {:.0} ms, dry {:.0} ms; \
                     retired meanwhile {} scene(s) a newer frame redraws ({} still pending), kept {}",
                    sched.frames(),
                    scene.len(),
                    around1.0.saturating_sub(around0.0) / 1000,
                    (around1.1 - around0.1) * 1000.0,
                    f64::from(around1.2.saturating_sub(around0.2)) / 48.0,
                    rb.0 - ra.0,
                    rb.1 - ra.1,
                    rb.2 - ra.2,
                ));
            }
            stall_note("present", &stall_mark);
            last_present_ms += now() - r0;
            last_present_shown &= outcome == PresentOutcome::Presented;
            if outcome == PresentOutcome::Presented {
                let t = now();
                let defer = playback.pipeline_defer_report().0;
                let budget = playback.gpu_budget_report().1;
                let busy: Vec<u64> = sched.smp().map(|s| s.worker_busy_us()).unwrap_or_default();
                let game = (sched.host.lock().unwrap().state.now_us(), sched.frames());
                let gap = t - gap_last_shown;
                if gap_last_shown > 0.0 && sched.frames() > WARMUP_FRAMES && sched.frames() >= ff_to {
                    if gap > 50.0 {
                        gap_total.0 += 1;
                        gap_total.1 += gap;
                    }
                    if gap_worst.len() < GAPS_KEPT || gap > gap_worst[0].0 {
                        let e = (
                            gap,
                            sched.frames(),
                            gap_declined,
                            defer.saturating_sub(gap_defer0),
                            budget.saturating_sub(gap_budget0),
                            format!(
                                "game {:.0} ms over {} frame(s) | {}",
                                game.0.saturating_sub(gap_game0.0) as f64 / 1000.0,
                                game.1.saturating_sub(gap_game0.1),
                                frame_contents(&gap_mark, &gap_busy0, &busy)
                            ),
                        );
                        if gap_worst.len() < GAPS_KEPT {
                            gap_worst.push(e);
                        } else {
                            gap_worst[0] = e;
                        }
                        gap_worst.sort_by(|a, b| a.0.total_cmp(&b.0));
                    }
                }
                gap_last_shown = t;
                gap_game0 = game;
                gap_declined = 0;
                gap_mark = StallMark::now();
                gap_defer0 = defer;
                gap_budget0 = budget;
                gap_busy0 = busy;
            } else {
                gap_declined += 1;
            }
            if sched.smp().is_some() {
                smp::trace_w0(b'P', r0, now());
            }
            // >>> A DECLINED PRESENT IS AN UNPRESENTED FRAME TOO - see `carry_unpresented`.
            // Every `Skipped` arm (the GPU budget, the queue-depth bound, a failed acquire)
            // returns before it renders a scene, and this frame's scenes - plus everything
            // carried INTO it - were dropped here. A target the title paints once was then lost
            // for good: a football title's 1024x128 crowd-card atlas (0x940d1900) is painted only over
            // rendered frames ~1521-1524 of the stadium load, a phone run declined 117 presents,
            // and the stands came out EMPTY for the rest of the game while the desktop, which
            // declines none, drew the crowd.
            if outcome == PresentOutcome::Skipped {
                carry_unpresented(&mut carried, scene, &display_addrs);
            }
            let wb0 = now();
            // >>> AND THE GUEST WAITS FOR THEM, AS IT WOULD FOR ITS OWN GPU WORK. See
            // `writeback_sync_ms`: yield until this present's copies have landed (or the cap),
            // so the next guest frame reads pixels ONE frame old - the console's latency - and
            // not the two or more an asynchronous hand-over gives.
            if writeback_sync_ms > 0.0 && !fast {
                let t_wait = now();
                while playback.writeback_unlanded() > 0 && now() - t_wait < writeback_sync_ms {
                    next_tick().await;
                }
                writeback_wait_ms += now() - t_wait;
            }
            if sched.smp().is_some() {
                smp::trace_w0(b'w', wb0, now());
            }
            // A render target the title reads on the CPU gets its pixels back here - the
            // copies that landed since the last present, one or two frames behind the picture.
            // See `RttWriteback`.
            // Under SMP they are HELD for the next flip - see `writeback_at_flip`.
            if sched.smp().is_some() && writeback_at_flip() {
                held_writebacks.extend(playback.take_writebacks());
            } else {
                let writebacks = playback.take_writebacks();
                apply_writebacks!(writebacks);
            }
            if let PresentOutcome::Fatal(why) = outcome {
                crate::logging::report_fatal(&format!(
                    "RENDERER FAULT at frame {} - the run is over.\n{why}",
                    sched.frames()
                ));
                report.emit_final(
                    "status",
                    &format!(
                        "frame {} ENDED - the renderer cannot draw (live via WebGPU)",
                        sched.frames()
                    ),
                );
                break 'run;
            }
            let r1 = now();
            // `L`: everything after the present to the end of this frame's block.
            let _l = smp::W0Span::new(b'L');
            // >>> A PRESENT THAT DID NOT PRESENT IS NOT COUNTED AS ONE.
            //
            // Every arm that returns `Skipped` - an occluded tab, an acquire that failed, and
            // now the QUEUE-DEPTH BOUND - leaves the screen unchanged, and the depth bound
            // returns before it builds a single scene, so it costs microseconds. Counting
            // those would corrupt the two numbers this window exists to publish in opposite
            // directions at once: `presents` would say the run is presenting at full rate
            // while it is deliberately not, and `render_ms / presents` would be divided by a
            // pile of near-zero frames and report a render time nothing ever took. The bound
            // would then be invisible in exactly the panel a reader uses to judge it, and it
            // would look like a speed-up. `GPU BACKPRESSURE` carries the declines instead.
            if outcome == PresentOutcome::Presented {
                // Counted from the first present, warmup included, for the same reason the
                // frame total is: what this is read against is `frames_total`, and a ratio
                // whose two halves start counting at different frames is not a ratio.
                presents_total += 1;
                if sched.frames() > WARMUP_FRAMES {
                    render_ms += r1 - r0;
                    presents += 1;
                }
            }
            if presents >= PERF_WINDOW {
                // `D`: building the panel's reports - see `smp::W0Span`.
                let _d = smp::W0Span::new(b'D');
                let cpu_avg = if cpu_frames > 0 { cpu_ms / cpu_frames as f64 } else { 0.0 };
                let render_avg = render_ms / presents as f64;
                let cpu_fps = if cpu_avg > 0.0 { 1000.0 / cpu_avg } else { 0.0 };
                // ...and WHERE the render time went. "render 32 ms" names no cause, and
                // the three parts have three different fixes: build is Rust in wasm,
                // encode is one wasm/JS boundary crossing per WebGPU call (so it scales
                // with the DRAW COUNT, which is printed next to it), and submit is the
                // queue and swapchain.
                let s = playback.take_split();
                let np = s.presents.max(1) as f64;
                // `encode_chain` splits ITSELF into prepare / upload / pass, and it can do
                // that here now: the renderer holds `performance.now()` (see `perf_now`),
                // where it used to hold a `std::time::Instant` that does not exist on wasm32
                // and so reported zero for every phase. A zero split read as "encode costs
                // nothing anywhere" on the engine where encode is most of the render, so if
                // the clock is ever NOT installed this says which case it is rather than
                // publishing the zeros.
                let inner = if !vitaslop_platform::gpu::wasm_clock_installed() {
                    " (no inner split: no wasm clock installed - see gpu::set_wasm_clock)"
                        .to_string()
                } else {
                    // >>> AND THE RESIDUAL, WHICH IS THE HALF THE SPLIT WAS HIDING.
                    //
                    // `prepare`/`upload`/`pass` are timed inside `encode_pass`; `encode` is the
                    // whole of `encode_chain`, which also retires buffers, grows or COMPACTS the
                    // resident geometry heap, precompiles pairs and assembles rendered cube
                    // maps - none of it timed. A reader naturally sums the three and assumes
                    // that is encode, and on a long device run it is NOT: measured there,
                    // `encode 19.3` against `prepare 12.8 + upload 0.8 + pass 1.5`, and on that
                    // run's worst frame **107.3 ms against 8.8**. Ninety-eight milliseconds with
                    // no name is worse than no split at all, because the split looks complete.
                    // This is the same lesson `prepare` already learned
                    // [[vitaslop-prepare-split-reports-its-own-residual]].
                    let named = s.prepare_ms + s.upload_ms + s.pass_ms;
                    format!(
                        " (prepare {:.1}, upload {:.1} [arena {:.1} = create {:.1} + write {:.1}, ubo-bg {:.1}], pass {:.1}, CHAIN {:.1} [precompile {:.1}, retire {:.1}, resident-heap {:.1}] :: head {:.1} (sweeps {:.1} + scans {:.1} + rtt {:.1}, other {:.1}), scene-loop {:.1} (outside passes {:.1}), passes-wall {:.1} (clip-verdict {:.1} over {:.0} programs INTERPRETED, other unnamed {:.1}), tail {:.1})",
                        s.prepare_ms / np,
                        s.upload_ms / np,
                        s.arena_ms / np,
                        s.arena_create_ms / np,
                        s.arena_write_ms / np,
                        s.ubo_bg_ms / np,
                        s.pass_ms / np,
                        (s.encode_ms - named).max(0.0) / np,
                        s.precompile_ms / np,
                        s.retire_ms / np,
                        s.resident_ms / np,
                        // The residual BROKEN DOWN - see `Split::chain_head_ms`. Printed beside
                        // `CHAIN` rather than instead of it, because the two are derived
                        // differently (that one from `encode_ms`, these from spans inside
                        // `encode_chain`) and a disagreement between them is itself the finding.
                        s.chain_head_ms / np,
                        s.head_sweep_ms / np,
                        s.head_scan_ms / np,
                        s.head_rtt_ms / np,
                        (s.chain_head_ms
                            - (s.precompile_ms + s.retire_ms + s.resident_ms)
                            - (s.head_sweep_ms + s.head_scan_ms + s.head_rtt_ms))
                            / np,
                        s.scene_loop_ms / np,
                        (s.scene_loop_ms - s.pass_wall_ms) / np,
                        s.pass_wall_ms / np,
                        s.negw_ms / np,
                        s.clip_measures as f64 / np,
                        (s.pass_wall_ms - named - s.negw_ms) / np,
                        s.chain_tail_ms / np,
                    )
                };
                // Guest frames per PRESENT, stated rather than left to be inferred.
                //
                // The `fps` meter counts PRESENTS. The cpu figure is per GUEST FRAME. When the
                // loop runs more than one guest frame per present those are different rates, and
                // reading one against the other produces a phantom: 72.8 + 13.2 ms of measured
                // work against a 4 fps display looks like 150 ms a frame going somewhere
                // unaccounted, when really the loop ran four guest frames and presented once.
                // This ratio is the whole explanation and it costs one number.
                let per_present = cpu_frames as f64 / np;
                // >>> AND HOW MUCH OF `cpu` IS OURS RATHER THAN THE GUEST'S.
                //
                // `cpu` is the emulator thread's whole frame: the guest's translated code plus
                // every host call it made. WHICH HALF IT IS decides where any work goes, and
                // until this line existed that answer came from a desktop profile extrapolated
                // to the device - which has failed to predict a device result twice. The
                // estimate is sampled (about one call in 33, ~24 clock reads a frame, measured
                // +2.5% against full timing over a race), so it is marked `~` and carries its
                // sample count: a thin window has to be visibly thin. A run that IS paying for
                // full timing prints the measured figure instead and drops the tilde.
                let nf = cpu_frames.max(1) as f64;
                let hc_measured = hc_win_ms > 0.0;
                let hc_ms_avg = if hc_measured { hc_win_ms / nf } else { hc_win_est_ms / nf };
                let hc_share = if cpu_avg > 0.0 { 100.0 * hc_ms_avg / cpu_avg } else { 0.0 };
                let hc_calls_avg = hc_win_calls as f64 / nf;
                // >>> AND THE ONE WAY A SAMPLED ESTIMATE CAN LIE LOUDLY.
                //
                // One call in ~33 is timed and scaled by 33, so a SINGLE long call - a blocking
                // read, a collection, a compile - arrives on the panel multiplied by 33. Once in
                // thirty race windows that produced `15.5 ms (156% of cpu)`, which is not a
                // measurement of anything: host calls cannot cost more than the frame that
                // contains them. Reported rather than clamped, with the longest single sample of
                // the window beside it, because the reader who sees a 156% share and no
                // explanation has to work out the sampler's arithmetic to dismiss it - and the
                // reader who sees it CLAMPED to 100% cannot dismiss it at all.
                let hc_worst_ms = browser_sched::take_host_call_sample_max();
                let hc_impossible = hc_ms_avg > cpu_avg && cpu_avg > 0.0;
                let hc_note = if hc_impossible {
                    format!(
                        " >>> IMPOSSIBLE, so read it as ONE SCALED OUTLIER, not a share: the \
                         longest single timed call this window was {hc_worst_ms:.1} ms \
                         and the sampler multiplies one call by ~33"
                    )
                } else {
                    String::new()
                };
                let hc_line = if hc_measured {
                    format!(
                        " | host calls {hc_calls_avg:.0}/frame costing {hc_ms_avg:.1} ms \
                         ({hc_share:.0}% of cpu, every call timed)"
                    )
                } else if hc_win_samples > 0 {
                    format!(
                        " | host calls {hc_calls_avg:.0}/frame costing ~{hc_ms_avg:.1} ms \
                         ({hc_share:.0}% of cpu, estimated from {hc_win_samples} timed){hc_note}"
                    )
                } else {
                    format!(" | host calls {hc_calls_avg:.0}/frame, untimed")
                };
                let perf_line = format!(
                    "cpu {cpu_avg:.1} ms/frame ({cpu_fps:.0} fps uncapped, {per_present:.1} \
                     guest frames per present){hc_line} | render \
                     {render_avg:.1} ms = build {:.1} (PIPELINE WAIT {:.1}) + encode {:.1}{inner} + submit {:.1} \
                     [capture {:.1}, finish {:.1}, queue-submit {:.1}, maps {:.1}, present {:.1}] \
                     over {:.0} scenes / {:.0} draws ({:.0} gxp, {:.0} fixed)",
                    s.build_ms / np,
                    s.pipe_wait_ms / np,
                    s.encode_ms / np,
                    s.submit_ms / np,
                    s.sub_capture_ms / np,
                    s.sub_finish_ms / np,
                    s.sub_submit_ms / np,
                    s.sub_maps_ms / np,
                    s.sub_present_ms / np,
                    s.scenes as f64 / np,
                    s.draws as f64 / np,
                    s.gxp_draws as f64 / np,
                    s.fixed_draws as f64 / np,
                );
                // >>> AND THE WORST FRAME OF THE WINDOW, WITH ITS GUEST WORK. See `worst_cpu`.
                //
                // Appended to `perf_line` rather than emitted under an id of its own: a report id
                // names a DOM ELEMENT on the page, so an id the page does not define is written
                // to nothing at all and the line is silently lost. It cost a whole run to find
                // that, and the lesson is the one this file keeps relearning - an instrument that
                // fails by going quiet is indistinguishable from one with nothing to say.
                //
                // Ratios rather than raw fuel: "1.9x the mean frame for 1.0x the mean guest work"
                // is the whole diagnosis in two numbers, and a reader should not have to divide
                // two ten-digit counters to get it.
                let perf_line = if worst_cpu.0 > 0.0 && cpu_frames > 0 {
                    let fuel_mean = fuel_win as f64 / cpu_frames as f64;
                    let fuel_ratio = if fuel_mean > 0.0 { worst_cpu.1 as f64 / fuel_mean } else { 0.0 };
                    let cpu_ratio = if cpu_avg > 0.0 { worst_cpu.0 / cpu_avg } else { 0.0 };
                    // >>> THE VERDICT IS THE GAP BETWEEN THE TWO RATIOS, not a threshold on
                    // >>> either alone. A frame costing 1.4x the mean and burning 1.4x the guest
                    // instructions is the title doing more work and there is nothing here to fix;
                    // the same 1.4x frame burning 1.0x the instructions is OURS. Those two are
                    // one division apart, and a fixed threshold on fuel alone calls the first one
                    // ours as soon as the spike is small.
                    let verdict = if cpu_ratio < 1.25 {
                        "no spike in this window"
                    } else if fuel_ratio >= cpu_ratio * 0.8 {
                        "the GUEST did proportionally more work - the title, not us"
                    } else {
                        "OURS - the guest work did not rise with the frame"
                    };
                    format!(
                        "{perf_line} | WORST frame f{} {:.1} ms = {:.1}x the mean for {:.1}x the                          guest fuel ({} calls) -> {verdict}",
                        worst_cpu.3, worst_cpu.0, cpu_ratio, fuel_ratio, worst_cpu.2,
                    )
                } else {
                    perf_line
                };
                report.emit("perf", &perf_line);
                last_perf = perf_line.clone();
                // Everything below also goes to a `diag` element on the PAGE, not only to the
                // console.
                //
                // # Why the console is not enough
                // The console is unreachable on the device this most needs to be read on. Every
                // counter in this file was console-only, so a phone - the actual target, and the
                // only machine whose numbers are not a proxy - could show a frame rate and
                // nothing that explains it. A run whose diagnostics require a USB cable and
                // remote debugging is a run nobody profiles.
                let mut diag = String::new();
                let frame_no = sched.frames();
                // Emit one diagnostic line to BOTH sinks: the console (which a harness reads and
                // which keeps the frame number next to every line) and the page's `diag` element
                // (which is the only one a phone can show).
                // Each line carries a TAG saying which measurement it is.
                //
                // Without one the panel reads as duplicated output, and was reported as such:
                // `BuildWork::line` and `EncodeWork::line` are reused for the window MEAN and for
                // the WORST single frame, so their identical `build work/frame:` prefix appears
                // twice in a row (three times counting the decode tally), and three near-identical
                // 400-character lines look like the same line printed three times rather than
                // three different frames.
                //
                // Tagging them was not enough, and the report came back. In a STEADY window every
                // frame has the same draw count and the same counters, so the worst frame's
                // payload is not merely similar to the mean's - it is BYTE-IDENTICAL, and the tag
                // is the only thing that differs across 400 characters. That is a duplicate by any
                // reading. So an identical payload is now collapsed to one short line that SAYS it
                // is identical, which is both shorter and more informative than the repeat: "this
                // window was uniform" is a fact about the run, and it is exactly what the repeated
                // line was failing to convey. A window that is NOT uniform still prints both, which
                // is when the second line earns its space.
                // >>> THE CONSOLE IS NOT THE REPORT. Every one of these sections still
                // goes into `diag`, which is what the panel shows and what the dev-server
                // sink records - so nothing is lost. What is gated is the CONSOLE copy,
                // because eight multi-line blocks per window turn a player's dev tools
                // into a firehose, and this page is the product, not the instrument
                // ([[vitaslop-web-is-the-product-not-the-tool]]). Set
                // `VITASLOP_PERF_CONSOLE=1` to get them back while debugging.
                let to_console = perf_console();
                let line = |diag: &mut String, tag: &str, text: &str| {
                    if to_console {
                        web_sys::console::log_1(&JsValue::from_str(&format!(
                            "[perf] frame {frame_no} | {tag} | {text}"
                        )));
                    }
                    diag.push_str(tag);
                    diag.push('\n');
                    diag.push_str(text);
                    diag.push_str("\n\n");
                };
                // The worst-frame counterpart of `line`: `payload` is the worst frame's own
                // counters and `mean` the window mean's, already formatted. When they agree there
                // is nothing to compare, so `prefix` (its millisecond cost, which is NOT the mean's)
                // is printed on its own.
                let worst_line =
                    |diag: &mut String, tag: &str, prefix: &str, payload: &str, mean: &str| {
                        if payload == mean {
                            let text = format!(
                                "{prefix} - counters IDENTICAL to the window mean above, so this \
                                 window was UNIFORM (not repeated here)"
                            );
                            line(diag, tag, &text);
                        } else {
                            line(diag, tag, &format!("{prefix} | {payload}"));
                        }
                    };
                // >>> THE WARNINGS USED TO BE FIRST. THEY ARE NOW LAST, AND THAT IS DELIBERATE.
                //
                // This panel is read by being COPIED OUT OF A PHONE BROWSER BY HAND, and that
                // copy has a length limit neither this code nor the user controls. Putting the
                // warn block first meant a truncated paste kept 96 lines of prose and lost every
                // measurement below it - RENDER SPLIT, PREPARE SPLIT, SHADER BUILDS, the whole
                // reason the panel exists. Measurements first, then the warnings, so what
                // survives a clipboard is what ranks the next piece of work.
                //
                // The warnings are still at the same level and still say the same things; only
                // their POSITION changed. See the end of this function for the emission.
                //
                // WHAT WE PRESENTED, when the probe is on. FIRST in the panel now, because it
                // answers the question a silent panel raises: a healthy set of counters over a
                // blank screen is either a blank picture or a picture nobody showed, and nothing
                // else in this panel can tell those apart.
                if let Some(probe) = playback.take_probe_report() {
                    line(&mut diag, "PRESENTED SURFACE", &probe);
                }
                // >>> AND THE RUN'S WORST FLAT-SATURATED FRAME, which the line above cannot
                // carry: it describes ONE frame and the defect this exists for is a flicker.
                if let Some(v) = vivid_report() {
                    line(&mut diag, "FLAT-COLOUR FRAMES", &v);
                }
                line(&mut diag, "RENDER SPLIT", &perf_line);
                // >>> A PARALLEL RUN SAYS WHERE ITS WORKERS' TIME WENT. `cpu` above is the RUN
                // worker's wall clock per frame, which under SMP is mostly waiting on the guest
                // workers; this is what they did meanwhile - busy share, resumes, which threads
                // each one holds - and whether the one host lock is what they queue on.
                if let Some(s) = sched.smp() {
                    let text = s.report(&mut smp_snap);
                    line(&mut diag, "SMP", &text);
                }
                // >>> AND WHETHER THE GPU IS THE ONE HOLDING THINGS UP. See the
                // `on_submitted_work_done` call in `present` for why this exists: `arena write`
                // reached 10.8 ms of a 20.4 ms render on the device, with single writes blocking
                // for hundreds of milliseconds, and a blocked write cannot say whether the GPU
                // is saturated or the staging path is at fault. Those need opposite fixes.
                {
                    let raw = playback.gpu_done_us.load(std::sync::atomic::Ordering::Relaxed);
                    let done = raw as f64 / 1000.0;
                    if raw != u64::MAX {
                        line(
                            &mut diag,
                            "GPU WORK-DONE LATENCY",
                            &format!(
                                "{done:.1} ms from a submit to the GPU reporting everything \
                                 submitted is finished. >>> COMPARE IT WITH `period` IN PACING, \
                                 NOT WITH 16.7: the surface presents FIFO, so this covers GPU \
                                 execution PLUS the event-loop dispatch of the callback PLUS any \
                                 wait behind the present, and a vsync-paced run is EXPECTED to \
                                 read about one period. Well ABOVE the period, beside a large \
                                 `arena write`, is the GPU genuinely behind - then the write \
                                 stall is only where that surfaces and the fix is less GPU work \
                                 (multisampling, target sizes, draws). At or BELOW the period, \
                                 beside a large `arena write`, the GPU is keeping up and the \
                                 block is OURS (a write aimed at a buffer still in flight, or an \
                                 exhausted staging ring) - there N-buffering the per-pass arenas \
                                 is the fix, with a capacity bound. It CANNOT separate GPU time \
                                 from callback latency; for that a timestamp query is needed. \
                                 One promise per present, off the critical path; this is the \
                                 PREVIOUS window's value.",
                            ),
                        );
                    }
                }
                // >>> AND WHETHER THE QUEUE-DEPTH BOUND IS THE REASON THE RATE IS WHAT IT IS.
                //
                // Without this line the bound is invisible and indistinguishable from the
                // emulator simply being slow: presents go down, `render` goes down with them
                // (the declined frames cost nothing), and every counter in the panel looks
                // HEALTHIER than it did while the page was freezing. A throttle nobody can see
                // in the panel is a throttle that gets diagnosed as something else.
                {
                    let (n, limit, arms, armed) = playback.backpressure_report();
                    if limit > 0 {
                        line(
                            &mut diag,
                            "GPU BACKPRESSURE",
                            &format!(
                                "the queue-depth bound is {} right now; it was ARMED {arms} time(s) this run and DECLINED {n} present(s) while armed. >>> READ THE ARM COUNT FIRST: at zero the bound has never engaged, the declines are zero with it, and NOTHING here touched the run - so a low frame rate beside `ARMED 0 time(s)` is not this. The bound arms only when a single `queue.write_buffer` BLOCKS for {:.1} ms or more, which no copy of a few hundred KB does (a healthy run's worst over the whole run was 0.6 ms for 288 KB); a blocking write means the thread is waiting on the staging ring to retire, and a worker parked there turns no event loop at all - no decoder callback, no input, no pacing. Each arming declines AT MOST {} present(s) - and only one whose queue already holds {limit} submit(s) - because a declined present is a whole event-loop turn with no encode and no submit, which is what lets the staging ring retire. If the ring is still stuck the next frame's write blocks again and arms again, so the rate settles on measurement rather than on a fixed sentence: this WAS 180 presents, and one 117.8 ms write then cost 215 frames on a GPU whose own timestamp query read 4.1 ms. It is deliberately NOT gated on `on_submitted_work_done`: that promise read 897 ms on a window whose timestamp query measured 3.9 ms of GPU work, so it is callback dispatch latency, and arming on it throttled a healthy run to a third of its rate. `VITASLOP_GPU_QUEUE_DEPTH=0` disables the bound entirely; the default is 2.",
                                if armed { "ARMED" } else { "idle" },
                                STALL_WRITE_US as f64 / 1000.0,
                                STALL_ARM_PRESENTS,
                            ),
                        );
                    }
                }
                {
                    let e = std::mem::take(&mut playback.early);
                    let b = e.batches.max(1) as f64;
                    line(
                        &mut diag,
                        "EARLY COMPLETION",
                        &format!(
                            "{} batch(es) this window ({:.1} scenes, {:.0} draws each), {} with no readback to wait on, {} GAVE UP; wall per batch {:.1} ms before the submit + {:.1} ms submit-to-landed, worst {:.0} ms. An early batch renders every offscreen scene of the frame so far at the guest's own GPU wait (sceGxmFinish / notification wait), PRESENTED OR NOT - so this GPU work is outside the GPU BUDGET, and a large submit-to-landed figure is the queue ahead of it.",
                            e.batches,
                            e.scenes as f64 / b,
                            e.draws as f64 / b,
                            e.unwaited,
                            e.gave_up,
                            e.pre_wait_ms / b,
                            e.post_wait_ms / b,
                            e.worst_ms,
                        ),
                    );
                }
                {
                    let (on, n, ms, burn, lag_n, lag_seen) = playback.gpu_budget_report();
                    line(
                        &mut diag,
                        "GPU BUDGET",
                        &format!(
                            "{} - declined {n} present(s) this run to keep the GPU queue bounded ({lag_n} of them by the LAG rule alone: the oldest unfinished submit older than {GPU_LAG_MS} ms); newest measured frame {ms:.1} ms of GPU.{} A present is made only when that much wall time has accrued since the last, and none is made while a readback of a HEAVY frame (>= {GPU_HEAVY_MS} ms) has been stuck for {GPU_STALE_MS} ms - the queue itself. A device that keeps up declines none. `VITASLOP_GPU_BUDGET=0` is the arm back.",
                            if on { "ON" } else { "OFF (VITASLOP_GPU_BUDGET=0)" },
                            format_args!("{lag_seen}{}", if burn > 0 { format!(" >>> TEST RIG ARMED: VITASLOP_GPU_BURN={burn}.") } else { String::new() }),
                        ),
                    );
                }
                {
                    let (skips, waits, in_flight) = playback.pipeline_defer_report();
                    line(
                        &mut diag,
                        "PIPELINE DEFER",
                        &(format!(
                            "{} - declined {skips} present(s) this run while their new pipelines compiled (createRenderPipelineAsync), so the guest ran on instead of waiting; waited {waits} time(s) (the early batch, or a frame's compile pending over {:.0} ms); {in_flight} compiling now. `VITASLOP_PIPELINE_DEFER=0` is the arm back (every present waits). From each compile's start: {}",
                            if pipeline_defer_on() { "ON" } else { "OFF (VITASLOP_PIPELINE_DEFER=0)" },
                            pipe_defer_max_ms(),
                            settle_times_line(),
                        ) + &format!(
                            " | 16 MB-step heap {:.1} MB of pages",
                            vitaslop_platform::heap::private_heap_bytes() as f64 / (1024.0 * 1024.0)
                        )),
                    );
                }
                // >>> THE GPU'S OWN CLOCK, which the latency above cannot separate from the
                // event loop. See `GpuTimestamps`.
                // >>> AND SAY THE SATURATION VERDICT IN THE LINE ITSELF, because it is the one
                // question the whole section exists to answer and reading it used to mean
                // cross-referencing PACING two sections further down and dividing by hand.
                // A GPU busy for a SMALL share of the period is a GPU that is NOT the limit -
                // and then a large `arena write` or `submit` is this thread waiting on a queue
                // the GPU has already drained, which wants the opposite fix from less GPU work.
                {
                    let mut gt = playback.gxm.take_gpu_time_report();
                    let period = if ticks > 0 { tick_span_ms / ticks as f64 } else { 0.0 };
                    // `busy` is 0.0 when the window measured no frame at all, and then there
                    // is no share to state - appending one would put a confident percentage on
                    // a report whose own text says it measured nothing.
                    let busy = playback.gxm.last_gpu_ms_per_frame();
                    if busy > 0.0 && period > 0.0 {
                        let share = busy * 100.0 / period;
                        gt = format!(
                            "{gt} >>> AGAINST THIS WINDOW'S PERIOD OF {period:.1} ms THE GPU WAS \
                             BUSY {share:.0}% OF IT. Near 100% the GPU is the limit and the fix \
                             is less GPU work (target sizes, multisampling, pass splits, draws). \
                             Well under it the GPU is IDLE while this thread waits, and then \
                             `arena write`, `queue-submit` or `present` in the render split is \
                             where that wait surfaces - fix the depth and the staging path, not \
                             the GPU work."
                        );
                    }
                    line(&mut diag, "GPU TIME", &gt);
                }
                // >>> AND THE PACING, WHICH IS WHAT DECIDES HOW MANY OF THOSE FRAMES ANYONE SEES.
                //
                // `frames/tick` above 1.0 is the loop computing pictures and discarding them:
                // every tick presents at most the newest scene, so a tick that ran two frames
                // threw one away. `saturated` is how often the wall-time accumulator was pinned
                // at its catch-up cap, which is the state in which that happens forever - a
                // machine that is behind never catches up, it just stops showing half its work.
                // `slept` against `asked` is the tick floor: when the loop asks for 2 ms and
                // gets 6, the difference is the host's, not the emulator's, and no amount of
                // guest optimisation moves it.
                {
                    let nt = ticks.max(1) as f64;
                    let pacing = format!(
                        "{ticks} ticks | period {:.1} ms, of which slept {:.1} ms \
                         (asked for {:.1}) | \
                         {:.2} guest frames/tick (worst {tick_frames_max}, {idle_ticks} idle), \
                         {:.2} presents/tick | clock advanced {:.1} ms of game time per frame (pacer charged {:.1}) | \
                         acc {:.1} ms at tick \
                         ({saturated_ticks} saturated at {MAX_CATCHUP_MS:.0} ms) | \
                         unaccounted {:.1} ms/tick | host timer runs {:.1} ms late (learned) \
                         | THIS WINDOW: {:.1} presented/s, {:.0}% speed (game clock advanced \
                         over wall time) - the `fps:` headline is a separate half-second \
                         meter published through the page, so if it disagrees with this line \
                         it is describing a different moment, not a different machine",
                        tick_span_ms / nt,
                        sleep_ms / nt,
                        sleep_asked_ms / nt,
                        tick_frames as f64 / nt,
                        presents as f64 / nt,
                        clock_adv_ms / tick_frames.max(1) as f64,
                        charged_ms / tick_frames.max(1) as f64,
                        acc_at_tick_ms / nt,
                        (tick_span_ms - sleep_ms - cpu_ms - render_ms) / nt,
                        timer_overshoot_ms(),
                        if tick_span_ms > 0.0 { presents as f64 * 1000.0 / tick_span_ms } else { 0.0 },
                        if tick_span_ms > 0.0 { clock_adv_ms * 100.0 / tick_span_ms } else { 0.0 },
                    );
                    line(&mut diag, "PACING", &pacing);
                }
                // >>> WHAT THE NGS MIX CARRIED, AND WHETHER IT CLIPPED.
                //
                // These counters existed and were printed by the DESKTOP binary's shutdown
                // only, so the host where audio already works could read them and the phone -
                // which has no console, whose only report is this panel, and which is the one
                // a user reports crackling on - could not. The clipping half was additionally
                // behind a `debug` tracing gate, so "does the mix clip" had no answer anyone
                // could get at without flooding the panel it would have been printed into.
                {
                    let mix = vitaslop_runtime::vita::at9::mix_report();
                    if !mix.is_empty() {
                        line(&mut diag, "NGS MIX", &mix.join("\n"));
                    }
                }
                // >>> THE TWO NUMBERS THAT SAY WHETHER THE RING COUNTERS ABOVE ARE AN AUDIO
                // >>> PROBLEM AT ALL, AND THEY MEAN DIFFERENT THINGS.
                //
                // A capture reading `UNDERRUN 25%` beside `OVERRUN 50%` looks like a broken
                // backend and is not one: it is a RATE fault, and the ring's own counters
                // cannot name it because they all describe the ring.
                //
                // `sceAudioOutOutput` parks one grain of VIRTUAL time, so SOUND / CLOCK is
                // 1.00 on a healthy path at any frame rate - and it stays 1.00 when the CLOCK
                // is the thing that is wrong. What catches that is the CLOCK PER DISPLAYED
                // FRAME in display periods: it is the title's own vblank divisor, so a whole
                // number (1 = 60 fps, 2 = 30). One retail title read 0.985 sound/clock while
                // charging 2.99 periods a frame for a limiter that waits for two, and that
                // extra period is what made it produce 1.7 s of audio per second of real time
                // on a phone - filling the ring, dropping a third of it, and starving on the
                // next hitch.
                {
                    let (produced, flips, clock_us) = {
                        let host = sched.host.lock().unwrap();
                        (
                            host.state.audio_produced_seconds(),
                            host.state.flip_count(),
                            host.state.now_us(),
                        )
                    };
                    let clock_s = clock_us as f64 / 1.0e6;
                    // >>> AND THE SAME RATIO OVER THIS WINDOW, BECAUSE THE CUMULATIVE ONE
                    // >>> CANNOT ANSWER THE QUESTION IT IS ASKED.
                    //
                    // `produced / clock_s` counts from the start of the RUN, boot included.
                    // A title that spends nine seconds loading with the clock running and
                    // nothing playing reads 0.90x for the rest of the run no matter how
                    // perfectly the audio path then behaves, and the gap never closes
                    // because it is behind, not falling behind. That reading was carried as
                    // "the audio defect" for a session and it establishes nothing.
                    //
                    // The window figure is the derivative: sound produced since the last
                    // panel over clock advanced since the last panel. THAT one is 1.00 on a
                    // healthy path, drops below it while the guest is loading and silent,
                    // and a run of windows under 1.00 during PLAY is the actual defect.
                    // Both are printed because they answer different questions and the
                    // cumulative one is the only one that can say how much sound a whole run
                    // owes.
                    let (dp, dc) = SOUND_CLOCK_WINDOW.with(|w| {
                        let (lp, lc) = w.get();
                        w.set((produced, clock_s));
                        (produced - lp, clock_s - lc)
                    });
                    if flips > 0 && clock_s > 0.0 {
                        let window = if dc > 0.05 {
                            format!("{:.2}x over this window ({dp:.1}s of sound against {dc:.1}s of clock)", dp / dc)
                        } else {
                            // Under a twentieth of a second of clock there is no ratio to
                            // report, only rounding - say so rather than print a number
                            // built out of two nearly equal figures.
                            "no window figure yet (too little clock advanced since the last panel)".to_string()
                        };
                        line(
                            &mut diag,
                            "CLOCK vs PICTURE vs SOUND",
                            &format!(
                                "the clock advanced {:.2} display periods per displayed frame - the title's own vblank divisor, so a WHOLE number (1 = 60 fps, 2 = 30); a fraction, or one period more than its limiter waits for, is game time no frame accounted for and is what fills the audio ring. Sound: {window}. Cumulative {produced:.1}s against {clock_s:.1}s of clock ({:.2}x) - THE CUMULATIVE ONE INCLUDES BOOT AND EVERY LOAD, so it is a debt, not a rate; read the WINDOW figure to judge the audio path. Audio is billed in clock time, so a healthy window is 1.00 at any frame rate and does not move when the clock is wrong.",
                                clock_s * 60.0 / flips as f64,
                                if clock_s > 0.0 { produced / clock_s } else { 0.0 },
                            ),
                        );
                    }
                }
                // >>> HOW FAST THE MOVIE DECODER IS ACTUALLY DELIVERING PICTURES.
                //
                // A device reported the title-screen movie as "frame, black, frame" and
                // nothing on this panel could say what rate it was arriving at - see
                // `avcdec::movie_report`. Silent unless a movie was decoded.
                {
                    let paced_frames = sched.frames().saturating_sub(frames_at_pace_start);
                    let mut movie = vitaslop_runtime::vita::avcdec::movie_report(paced_frames);
                    if !movie.is_empty() {
                        // A callback-driven decoder can only answer on a TASK, so its ceiling
                        // is how often this worker reaches the event loop at all. The tick
                        // gives it one turn a displayed frame; this is what the idle path adds
                        // on top, and at zero the decoder's whole budget is that one turn.
                        // >>> THE RATE, OVER THIS WINDOW, BECAUSE THE RUN AVERAGE IS A LIE
                        // >>> WHENEVER THE MOVIE STARTS PART WAY THROUGH.
                        //
                        // The cumulative figure above divides by every frame since the pacing
                        // meters reset. This title's front end starts its movie around frame
                        // 1300 of a run counting from 900, which reads as 0.34 pictures a frame
                        // where the title is asking for exactly ONE - a factor of three, in the
                        // direction that makes a healthy decoder look starved. That is how long
                        // a movie diagnosis can be spent on a denominator.
                        let (sub, del, calls, empty) =
                            vitaslop_runtime::vita::avcdec::movie_counters();
                        let win_frames = (tick_frames as f64).max(1.0);
                        movie.push(format!(
                            "movie this window: {:.2} access units and {:.2} pictures per \
                             displayed frame over {tick_frames} frames, {} of {} calls empty. \
                             This is the RATE; the line above is the run average",
                            (sub - last_movie.0) as f64 / win_frames,
                            (del - last_movie.1) as f64 / win_frames,
                            empty - last_movie.3,
                            calls - last_movie.2,
                        ));
                        last_movie = (sub, del, calls, empty);
                        // The movie's SOUND, on the same terms: cumulative counters, because
                        // the one-shot warnings cannot say whether a starve or a resync fired
                        // once or on every call, and that is the whole question when the
                        // sound repeats. Near the top of the panel on purpose - a phone's
                        // clipboard truncates the paste and the warnings at the bottom are
                        // what it loses.
                        if let Some(line) = vitaslop_runtime::vita::video::movie_audio_report() {
                            movie.push(line);
                        }
                        let turns = browser_sched::event_loop_turns();
                        let per_frame =
                            if paced_frames > 0 { turns as f64 / paced_frames as f64 } else { 0.0 };
                        movie.push(format!(
                            "event loop: {turns} extra turns from the idle path \
                             ({per_frame:.2} per displayed frame, on top of the one the tick \
                             always gives). A decoder answers on a TASK, so this is the \
                             ceiling on how often it CAN answer"
                        ));
                        line(&mut diag, "MOVIE", &movie.join("\n"));
                    }
                }
                // >>> THE GUEST'S OWN HEAPS, AND WHETHER THE TITLE IS DRAINING THEM.
                //
                // A device reported thousands of `sceClibMspaceMemalign` failures, and nothing
                // could tell an ordinary tight pool from a release path this engine does not
                // implement. `allocs` against `frees` is exactly that distinction, and it
                // belongs on the panel because the device is where the report came from and
                // the console there does not exist.
                {
                    let spaces = sched.host.lock().unwrap().state.mspace_report();
                    if !spaces.is_empty() {
                        line(&mut diag, "GUEST HEAPS", &spaces.join("\n"));
                    }
                }
                // >>> WHETHER THE SAVE IS ACTUALLY REACHING STORAGE.
                //
                // "did my progress get kept?" cannot be answered by looking at the screen,
                // and it is answered wrongly by silence - which is what this said before it
                // existed. A count, the container's size and what each rebuild cost the
                // frame, so a save that is written is visible and one that FAILED says so
                // in the panel the user can copy.
                if persist.is_some() {
                    let text = match &save_error {
                        Some(e) => format!(
                            "WRITING THIS TITLE'S SAVE TO THIS BROWSER FAILED: {e}. Progress \
                             from here will be lost when the tab closes. {saves} write(s) \
                             succeeded before that."
                        ),
                        None if saves == 0 => "the game has not saved anything this run \
                             (nothing to write - this is normal until it does)"
                            .to_string(),
                        None => format!(
                            "{saves} write(s), container now {:.1} KB, {:.1} ms of frame time \
                             spent building them in total",
                            save_bytes as f64 / 1024.0,
                            save_ms
                        ),
                    };
                    line(&mut diag, "GAME DATA (the guest's own save)", &text);
                }
                // >>> HOW OFTEN THE TITLE'S FILES ARE ACTUALLY READ OUT OF STORAGE.
                //
                // A V8 profile put the sync OPFS `read` at 2-3% of the worker during a race
                // (the title streams its own video and music through its own file layer),
                // and a share cannot say whether that is many small reads - a call-count
                // problem the read-ahead window answers - or a few large ones, which is the
                // storage's own speed. The counts can, and they survive a busy machine.
                {
                    static LAST: std::sync::Mutex<(u64, u64, u64)> = std::sync::Mutex::new((0, 0, 0));
                    let now = opfs::opfs_read_counts();
                    let mut last = LAST.lock().unwrap();
                    let (reads, bytes, hits) = (now.0 - last.0, now.1 - last.1, now.2 - last.2);
                    *last = now;
                    line(
                        &mut diag,
                        "STORAGE (this window)",
                        &format!(
                            "{reads} OPFS reads moving {:.2} MB ({:.1} KB each), {hits} more calls served from the 64 KB read-ahead window | cumulative {} reads, {:.1} MB, {} window hits",
                            bytes as f64 / (1024.0 * 1024.0),
                            if reads > 0 { bytes as f64 / reads as f64 / 1024.0 } else { 0.0 },
                            now.0,
                            now.1 as f64 / (1024.0 * 1024.0),
                            now.2,
                        ),
                    );
                    // >>> AND WHAT THOSE READS COST, WHICH THE COUNT ABOVE CANNOT SAY.
                    //
                    // Once the reads come out of the storage worker's page ring, a hit is a
                    // copy out of shared memory and a miss is a thread hop with an
                    // `Atomics.wait` in it - and the count is the same number either way. The
                    // ring was shipped to take the synchronous OPFS stall off this thread, a
                    // device dump was taken with it live, and the dump could not say whether
                    // the read-ahead served a single call. This is that answer: a high miss
                    // share means the 16-page read-ahead is not reaching what the title asks
                    // for next, and the waited milliseconds are what the emulator thread
                    // actually lost to storage.
                    static LASTR: std::sync::Mutex<(u64, u64, f64)> =
                        std::sync::Mutex::new((0, 0, 0.0));
                    if let Some(now) = opfs::ring_read_counts() {
                        let mut last = LASTR.lock().unwrap();
                        let (h, m, w) = (now.0 - last.0, now.1 - last.1, now.2 - last.2);
                        *last = now;
                        line(
                            &mut diag,
                            "STORAGE RING (this window)",
                            &format!(
                                "{h} page hits + {m} misses ({:.0}% missed), {w:.1} ms waited \
                                 on the storage worker | cumulative {} hits, {} misses, \
                                 {:.0} ms waited. A miss is a thread hop; a hit is a memcpy. \
                                 If the miss share is high the read-ahead is not reaching what \
                                 the title asks for next.",
                                if h + m > 0 { m as f64 * 100.0 / (h + m) as f64 } else { 0.0 },
                                now.0,
                                now.1,
                                now.2,
                            ),
                        );
                    }
                }
                // >>> WHERE THE IDLE CLOCK WENT, BY (wait kind, thread) - the instrument
                // that names a PARKED thread. It found the display-wait double-charge on
                // the desktop, and the browser is the one engine where a thread parks
                // forever with everything else healthy (a movie loop stalled at its fifth
                // frame while the game runs on) - which no other counter on this panel can
                // name. Largest owner first, the same shape the desktop prints at shutdown.
                {
                    let idle = sched.host.lock().unwrap().state.idle_attribution();
                    if !idle.is_empty() {
                        let total: u64 = idle.iter().map(|(_, us, _)| us).sum();
                        let mut s = format!("idle clock {:.1}s bought by:\n", total as f64 / 1e6);
                        for (owner, us, jumps) in idle.iter().take(8) {
                            s.push_str(&format!(
                                "  {:>8.3}s over {jumps:>8} jump(s) - {} on thread {:#x}\n",
                                *us as f64 / 1e6,
                                owner.kind.name(),
                                owner.thid,
                            ));
                        }
                        line(&mut diag, "IDLE ATTRIBUTION", &s);
                    }
                }
                // >>> AND WHICH THREADS ARE PARKED RIGHT NOW, AND IN WHAT.
                //
                // IDLE ATTRIBUTION above is a TIMED-wait instrument: it accounts for the clock
                // a park BOUGHT, so a thread parked on something with no deadline - a signal
                // wait, a join, a mutex nobody releases - buys nothing and never appears there.
                // That is precisely the shape of a hang, and the browser-only stall this panel
                // exists for (a movie loop that stops after its fifth access unit while the
                // game runs on) is exactly that shape. So the panel needs the other question:
                // for every LIVE thread, is it parked, and on which object.
                //
                // Per THREAD rather than per object, and parked threads only: the page keeps a
                // bounded number of DISTINCT lines (`vitaslop_platform::diag::RING_CAP`) and the
                // whole-machine sync dump the desktop watchdog prints
                // (`VitaState::debug_sync_dump`) would fill it by itself.
                {
                    let blocked = sched.host.lock().unwrap().state.blocked_threads();
                    if !blocked.is_empty() {
                        let mut s = format!("{} parked thread(s):
", blocked.len());
                        // A retail title runs on the order of 20 threads, so this prints them
                        // ALL rather than a head: the one that matters in a stall is exactly
                        // the one an arbitrary cut would drop, and it cost a run to find that
                        // out. The section is a single panel entry with embedded newlines, so
                        // its length does not eat the page's distinct-line budget.
                        // >>> ONE CONSTANT, USED BY BOTH THE CUT AND THE NOTE ABOUT THE CUT.
                        // These were 48 and 16, so a run with 17 parked threads printed all
                        // seventeen and then said "... and 1 more" - a thread that did not
                        // exist, in the one section a person reads when a title has STOPPED.
                        // The user reported a stuck game and this line told them the evidence
                        // was incomplete when it was not.
                        const SHOWN: usize = 48;
                        for (thid, name, state) in blocked.iter().take(SHOWN) {
                            s.push_str(&format!("  thid {thid:#x} {name:?}: {state}
"));
                        }
                        if blocked.len() > SHOWN {
                            s.push_str(&format!("  ... and {} more
", blocked.len() - SHOWN));
                        }
                        line(&mut diag, "BLOCKED THREADS", &s);
                    }
                }
                // >>> EVERY GUEST FILE OPERATION SO FAR, in order (`host::io_journal`): the
                // instrument a phone-only boot failure needs, because a mount that fails does so
                // in one read's offset or bytes and nothing else in this dump shows a single
                // read. Diff it against a desktop run's; the first differing line is the
                // defect. Rebuilt only when it has grown - it is thousands of lines.
                {
                    use vitaslop_runtime::host::io_journal;
                    thread_local! {
                        static JOURNAL_TEXT: std::cell::RefCell<(usize, String)> = const { std::cell::RefCell::new((0, String::new())) };
                    }
                    let (lines, dropped) = io_journal::snapshot();
                    if !lines.is_empty() {
                        let s = JOURNAL_TEXT.with(|c| {
                            let mut c = c.borrow_mut();
                            if c.0 != lines.len() || dropped > 0 {
                                let mut s = format!(
                                    "{} guest file operation(s) in call order (cap {}; {dropped} more after it). Each read: `@offset len N -> got hHASH` (hash of the first+last 256 bytes). Diff against a desktop run of the same title - the first line that differs is where the device's file layer disagrees.\n",
                                    lines.len(),
                                    io_journal::CAP
                                );
                                for l in &lines {
                                    s.push_str(l);
                                    s.push('\n');
                                }
                                *c = (lines.len(), s);
                            }
                            c.1.clone()
                        });
                        line(&mut diag, "IO JOURNAL", &s);
                    }
                }
                // `VITASLOP_CALL_TABLE`: what every thread is calling, deduplicated - see
                // `vitaslop_runtime::call_table`. Empty (and absent) unless the knob is set.
                {
                    let s = vitaslop_runtime::call_table::report();
                    if !s.is_empty() {
                        line(&mut diag, "CALL TABLE", &s);
                    }
                    let s = vitaslop_runtime::call_table::trace_hits_report();
                    if !s.is_empty() {
                        line(&mut diag, "TRACE HITS", &s);
                    }
                }
                // Every timed wait that EXPIRED, and what produced the guest time it waited -
                // see `vitaslop_runtime::host::timed_out_waits`. Absent when none has.
                {
                    let (lines, dropped) = vitaslop_runtime::host::timed_out_waits();
                    if !lines.is_empty() {
                        let mut s = format!(
                            "{} timed wait(s) expired ({dropped} more past the cap). A timeout the console would not reach is time this clock produced - read which source dominates.\n",
                            lines.len()
                        );
                        for l in &lines {
                            s.push_str(l);
                            s.push('\n');
                        }
                        line(&mut diag, "TIMED OUT WAITS", &s);
                    }
                }
                ticks = 0;
                tick_frames = 0;
                charged_ms = 0.0;
                clock_adv_ms = 0.0;
                tick_frames_max = 0;
                idle_ticks = 0;
                sleep_ms = 0.0;
                sleep_asked_ms = 0.0;
                tick_span_ms = 0.0;
                acc_at_tick_ms = 0.0;
                saturated_ticks = 0;
                // >>> AND THE RUN'S OWN WORST FRAMES, WHICH NO WINDOW CAN SHOW. See `slowest`.
                //
                // Placed high in the panel, directly under the rate: when a user reports a
                // stall, this is the first line that can answer it, and everything below
                // describes a window that has already moved past the stall.
                {
                    let worst: Vec<String> = slowest
                        .iter()
                        .rev()
                        .map(|(f, ms, calls)| format!("f{f} {ms:.0} ms ({calls} calls)"))
                        .collect();
                    line(
                        &mut diag,
                        "SLOWEST FRAMES, cumulative for the run",
                        &format!(
                            "{frames_total} guest frames, {presents_total} presented ({:.2} \
                             frames per present) | worst: {} | WORST write_buffer OF THE RUN \
                             {:.1} ms for {:.0} KB | {}",
                            frames_total as f64 / presents_total.max(1) as f64,
                            worst.join(", "),
                            // >>> ON THIS LINE BECAUSE THIS LINE SURVIVES THE HANG. The windowed
                            // copy on the ENCODE line has rolled over by the time a frozen page
                            // can be read - see `gpu::BUFFER_WRITE_WORST_RUN`.
                            vitaslop_platform::gpu::buffer_write_worst_run_us_kb().0,
                            vitaslop_platform::gpu::buffer_write_worst_run_us_kb().1,
                            // >>> AND HOW MANY THERE WERE. A single worst is the number a
                            // maximum can give; whether the run stalled ONCE or forty times,
                            // and what the frame had queued ahead of the worst one, is the
                            // question - and the per-stall warning that carries it is dropped
                            // by the warnings panel. See `gpu::write_stall_census`.
                            vitaslop_platform::gpu::write_stall_census()
                                .unwrap_or_else(|| "no write_buffer stall over 100 ms".into()),
                        ),
                    );
                }
                // >>> WHAT THE PLAYER SEES FREEZE - see `gap_worst`.
                {
                    let worst: Vec<String> = gap_worst
                        .iter()
                        .rev()
                        .map(|(g, f, n, d, b, what)| {
                            format!("{g:.0} ms to f{f} ({n} declined: {d} for a compile, {b} for the GPU budget) [{what}]")
                        })
                        .collect();
                    line(
                        &mut diag,
                        "LONGEST DISPLAY GAPS, cumulative for the run",
                        &format!(
                            "{} gaps over 50 ms between SHOWN presents, {:.1} s in all | worst: {}",
                            gap_total.0,
                            gap_total.1 / 1000.0,
                            worst.join(", ")
                        ),
                    );
                }
                // >>> THE FRAMES THAT COST SPEED - see `deficit_worst`. A load keeps pace and is
                // not here; what is here is time the emulated clock did not get.
                {
                    let worst: Vec<String> = deficit_worst
                        .iter()
                        .rev()
                        .map(|(f, d, w, g, p, shown, sv, what)| {
                            format!(
                                "f{f} -{d:.0} ms (wall {w:.0} = guest {g:.0} + present {p:.0} {} + serve {sv:.0} + other {:.0}) [{what}]",
                                if *shown { "P" } else { "s" },
                                (w - g - p - sv).max(0.0)
                            )
                        })
                        .collect();
                    line(
                        &mut diag,
                        "SLOWEST FRAMES BY LOST TIME, cumulative for the run",
                        &format!(
                            "{deficit_frames} frames fell behind the emulated clock, {:.1} s lost in all (warm-up and the pacer's own asked waits excluded) | worst: {}",
                            deficit_total_ms / 1000.0,
                            worst.join(", ")
                        ),
                    );
                }
                // >>> THE DEVICE BUDGET, ON THE DEVICE.
                //
                // These rows were built to be read on the DESKTOP - the argument being that the
                // device owns the rate while this code's BYTES and COUNTS are the same on both,
                // so a phone question can be answered without a phone. That argument is intact,
                // and it is exactly why the rows belong in a device capture too: the desktop run
                // says what this build CHOSE to upload, and this line says the device agrees it
                // did. Without it a capture carries only `WORST write_buffer OF THE RUN`, which
                // the staging belt drives to zero by moving the same megabytes down another
                // path - a serene reading over undiminished traffic. The volume row is the one
                // that cannot be fooled that way, and it is only printed here.
                {
                    let rows = vitaslop_platform::gpu::device_budget_rows();
                    let mut s = format!(
                        "arena upload transport: {}\n",
                        vitaslop_platform::gpu::upload_transport()
                    );
                    for r in &rows {
                        s.push_str(&format!(
                            "  {:<28} {:>24}   budget {:<10} {}\n",
                            r.name,
                            r.reading,
                            r.budget,
                            if r.pass { "ok" } else { ">>> BREACH" }
                        ));
                    }
                    for r in rows.iter().filter(|r| !r.pass) {
                        s.push_str(&format!("  >>> {}: {}\n", r.name, r.why));
                    }
                    line(&mut diag, "DEVICE BUDGET", &s);
                }
                // The surface's format, alpha mode and present mode. Every one is chosen from
                // what the platform offers, so every one can differ between desktop and phone.
                // >>> AND WHICH EMITTER THIS CAPTURE CAME OUT OF. A device A/B is two visits
                // with a rebuild between them, so the file has to say which arm it is, or the
                // pair rests on somebody's memory of which visit was which.
                line(
                    &mut diag,
                    "SHADER ARMS",
                    &vitaslop_platform::knobs::shader_arms_line(),
                );
                line(&mut diag, "SURFACE", playback.surface_line());
                // ...and WHAT `build` did to cost that, in counts rather than milliseconds.
                // `build` is the largest part of the render half here and there is no
                // `Instant` inside it on wasm32, so the only portable instrument is the
                // work itself. See `vitaslop_runtime::render::BuildWork`.
                let (bg_hit, bg_new) = vitaslop_platform::gpu::take_sampler_bg_counts();
                let build_mean = s.work.line(s.presents.max(1));
                line(
                    &mut diag,
                    "BUILD, window mean",
                    &format!(
                        "{build_mean} | sampler bind groups {:.1} reused ({:.1} from the previous draw, {:.1} from earlier in the pass) / {:.1} BUILT",
                        bg_hit as f64 / np,
                        vitaslop_platform::gpu::take_sampler_bg_prev() as f64 / np,
                        vitaslop_platform::gpu::take_sampler_bg_pass() as f64 / np,
                        bg_new as f64 / np,
                    ),
                );
                // ...and WHAT `encode` did, in the same units the desktop prints, for the same
                // reason: `encode` is the larger half of the render here and its three phases
                // are timed but not attributed. Bytes and call counts say whether it is upload
                // volume or per-call boundary overhead, which a millisecond never can.
                let encode_mean = s.enc_work.line(s.presents.max(1));
                line(&mut diag, "ENCODE, window mean", &encode_mean);
                // ...and how full the caches that grow with RUN LENGTH are. Every other line
                // here describes the frame; this one is the only one that can explain a cost
                // which appears only after an hour of play. See `GxmRenderer::cache_sizes`.
                line(&mut diag, "RENDERER CACHES", &playback.cache_sizes());
                // >>> IS THE GUEST'S LIGHT PROBE ACTUALLY BEING FED. See `RttWriteback`'s
                // counters: a dark probe and a probe that is never written back look identical
                // from here, and one of them raises the guest's exposure until it clamps.
                {
                    let (cap, del, skip, stale) = playback.writeback_counts();
                    let (ring_held, ring_released) = (playback.writeback.bufs.len(), playback.writeback.released);
                    let (age_mean, age_max) = playback.writeback_ages();
                    let (age_bound, age_declines, age_why) = playback.writeback_age_skips();
                    // >>> A SHARE, NOT A RATE. These four are CUMULATIVE over the run and
                    // `s.presents` is this WINDOW's - dividing one by the other produced
                    // "326.90 delivered per present", which is not a quantity that exists. The
                    // skip SHARE needs no denominator from outside and is the number that
                    // matters.
                    let share = if cap + skip > 0 {
                        100.0 * skip as f64 / (cap + skip) as f64
                    } else {
                        0.0
                    };
                    line(
                        &mut diag,
                        "RTT WRITEBACK",
                        &format!(
                            "copies reach the guest {age_mean:.0} ms after capture on average, \
                             {age_max:.0} ms at worst, this window. >>> AGE IS THE WASH, NOT \
                             ONLY THE SKIPS: measured on the desktop browser with \
                             `VITASLOP_RTT_WRITEBACK_DELAY_MS`, a baseball at-bat is correct at \
                             200 ms (frame mean 149,142,132) and WASHED at 400 ms \
                             (247,214,124) with every copy still delivered, because the \
                             guest's auto-exposure loop is fed pixels that old. The AGE BOUND \
                             (`VITASLOP_RTT_WRITEBACK_MAX_AGE_MS`={age_bound:.0}, 0 = off) \
                             DECLINED {age_declines} present(s) this run while the oldest copy \
                             in flight was older than that [by target: {age_why}]. The loop \
                             has WAITED {writeback_wait_ms:.0} ms in total this run for copies \
                             to land before the next guest frame \
                             (`VITASLOP_RTT_WRITEBACK_SYNC_MS`={writeback_sync_ms:.0}, 0 = off). | \
                             {cap} copies encoded, {del} handed to the guest, {skip} SKIPPED \
                             because every ring slot for that target was still mapped, {stale} \
                             dropped as older than a copy already applied - all four \
                             CUMULATIVE over the run, and {share:.0}% of the copies this \
                             run wanted to make were SKIPPED. >>> A \
                             SKIP SHARE THAT IS NOT NEAR ZERO IS THE DEFECT: the guest reads its \
                             light probe out of guest memory every frame, and a probe that is \
                             not written back stays at whatever its allocator left there - \
                             measured on the desktop, disabling the writeback entirely moves a \
                             baseball at-bat's frame mean from 135,132,124 to 203,180,144, i.e. \
                             the auto-exposure pins itself and the picture washes out. \
                             `delivered` well under `encoded` means the copies are landing later \
                             than they are being made and the ring is too short for this \
                             device's queue depth. | readback buffers held {ring_held}, \
                             {ring_released} released after their target went idle for 10 s.",
                        ),
                    );
                }
                // >>> WHICH VERTEX PLAN THE PIPELINES GOT. The per-pair reports for this go to
                // panels that keep 96 distinct lines and drop the rest, so on a title with
                // hundreds of pairs they answer a question about the panel. See
                // `vitaslop_platform::gpu::gxm::vertex_plan_census_line`.
                line(
                    &mut diag,
                    "VERTEX PLANS",
                    &vitaslop_platform::gpu::vertex_plan_census_line(),
                );
                // ...and the GUEST-MEMORY side of the same question. `RENDERER CACHES` covers
                // what the renderer holds; this covers what the capture holds, which is where
                // the largest budget in the project lives (192 MB of texture snapshots) and
                // where the clear-whole that the device kept reporting used to be.
                line(
                    &mut diag,
                    "SNAPSHOT CACHES",
                    &vitaslop_runtime::host::snapshot_cache_report(),
                );
                // >>> AND WHAT IS RESIDENT, WHICH THE PANEL HAS NEVER CARRIED.
                //
                // The wasm heap and the texture working set were already computed - for a
                // CONSOLE line. The diagnostics panel is what a user actually pastes, so the
                // one symptom nobody could ever act on was "the whole phone feels sluggish":
                // a report full of milliseconds and not one byte of residency. The wasm heap
                // is the number that matters most here because it is SHARED with the guest and
                // can never hand a page back - it only ever goes up, so a run that grows it is
                // taking memory from the device permanently, and no frame timing shows that.
                line(
                    &mut diag,
                    "MEMORY",
                    &format!(
                        "emulator wasm heap {} MB (shared with the guest, never returned to the OS - this one only goes UP), of which the RUST HEAP holds {} MB LIVE and has held {} MB at its peak - the peak is what took the pages, the live figure is what is still held, and a gap between them is a TRANSIENT that cost the device its address space anyway | GPU texture working set {} MB of a {} MB texture cache budget, of which at most {} MB is RETAINED across frames (the budget gates the BC -> ETC2 re-encode and cannot be lowered without trading picture; the retention bound can, and does not) | device reports {} | cache budgets scaled x{:.2}{}",
                        wasm_heap_mb(),
                        vitaslop_platform::heap::live_peak_mb().0,
                        vitaslop_platform::heap::live_peak_mb().1,
                        vitaslop_platform::gpu::texture_working_set_bytes() / (1024 * 1024),
                        vitaslop_platform::gpu::tex_cache_budget_now() / (1024 * 1024),
                        vitaslop_platform::gpu::tex_retain_budget_now() / (1024 * 1024),
                        match vitaslop_platform::knobs::device_memory_gb() {
                            Some(gb) => format!("{gb} GB"),
                            None => "nothing (no navigator.deviceMemory)".to_string(),
                        },
                        vitaslop_platform::knobs::memory_scale(),
                        // >>> WHAT THE ADAPTER SAYS, BESIDE WHAT `deviceMemory` SAYS, because on
                        // a phone the two disagree and only one of them is capped. Reported, not
                        // acted on - see `ADAPTER_LOOKS_MOBILE` for why wiring this to the
                        // budgets would spend picture quality.
                        if ADAPTER_LOOKS_MOBILE.load(std::sync::atomic::Ordering::Relaxed) {
                            " | NOTE the GPU adapter is a MOBILE part, which deviceMemory (capped at 8 GB by its own spec) cannot see. Budgets are deliberately NOT scaled from this: the texture budget gates the BC->ETC2 re-encode, so tightening it here would trade picture quality silently"
                        } else {
                            ""
                        },
                    ),
                );
                // WHO holds the Rust heap, when `VITASLOP_HEAP_OWNERS` armed the ledger.
                if let Some(owners) = vitaslop_platform::heap::owners_report() {
                    line(&mut diag, "MEMORY", &owners);
                }
                // ...and INSIDE `prepare`, when it was asked for. See `WindowSplit::prep`.
                if !s.prep.is_empty() {
                    line(&mut diag, "PREPARE SPLIT, window mean", &s.prep.line(s.presents.max(1)));
                }
                // >>> WHERE A SHADER BUILD'S TIME WENT, ON THE ENGINE THAT SHIPS.
                //
                // The desktop prints this split and the desktop is the WRONG MACHINE to read it
                // on: there `create_shader_module` is naga, a Rust WGSL front end, while here it
                // is the BROWSER's own compiler (Tint under Dawn), a different implementation
                // that is known to defer work to pipeline creation. A desktop reading of "66%
                // of the shader cost is the module compile" therefore says nothing about what a
                // phone pays, and this project has already ranked browser work off desktop
                // numbers once [[vitaslop-desktop-cannot-price-a-count-win]].
                //
                // Three numbers because they have three unrelated fixes: OUR translation is our
                // Rust, the module compile falls with the OPERATIONS a module performs (not its
                // source bytes - [[vitaslop-shader-compile-cost-is-the-backend-not-the-parse]]),
                // and pipeline creation additionally needs the draw's blend, depth, cull, format
                // and sample count and so cannot be moved off the frame at all.
                //
                // CUMULATIVE, not per window: these are once-per-pair costs that land in
                // whichever frame first draws the pair, so a window mean would divide a burst by
                // frames that did no shader work and report a number no frame ever paid.
                let (link_ms, module_ms, create_ms) =
                    vitaslop_platform::gpu::take_pipeline_build_split();
                let pre_ms = vitaslop_platform::gpu::take_precompile_ms();
                SHADER_BUILD_MS.with(|c| {
                    let mut c = c.borrow_mut();
                    c.0 += link_ms;
                    c.1 += module_ms;
                    c.2 += create_ms;
                    c.3 += pre_ms;
                    // The translations done AHEAD, at the patcher's pairs on the render worker's
                    // spare budget, and how many draws then found theirs waiting - see
                    // `vitaslop_gxp_shader::link_programs_memo`.
                    let (pre_link_ms, pre_n, hits) = vitaslop_platform::gpu::prelink_stats();
                    line(
                        &mut diag,
                        "SHADER BUILDS, cumulative",
                        &format!(
                            "{:.0} ms OUR translation (USSE -> IR -> WGSL text) + {:.0} ms the \
                             browser compiling that WGSL + {:.0} ms creating pipelines, all IN \
                             the frame that first drew the pair; plus {:.0} ms compiled AHEAD of \
                             any draw; {pre_link_ms:.0} ms translated AHEAD for {pre_n} named pair(s), \
                             {hits} draw-time translation(s) served from those",
                            c.0, c.1, c.2, c.3
                        ),
                    );
                });
                // >>> WHAT THE GUEST-CPU HALF MOVED, IN BYTES. The only phase instrument this
                // engine can have.
                //
                // `cpu N ms/frame` is one number covering translated guest code, the scheduler
                // and every capture phase, and wasm has no `Instant` to split it with - so a
                // device capture had NOTHING between "the guest cost 130 ms" and the render
                // counters below. That is exactly how a defect spending 44% of every frame
                // comparing 105.8 MB of texture went unseen here while being plainly visible in
                // the desktop profiler.
                //
                // A byte count needs no clock. Volume is a measurement in its own right: a phase
                // moving a hundred megabytes a frame is a volume problem whatever the clock says,
                // and this line alone would have named it.
                let bytes = vitaslop_runtime::perf::take_bytes();
                let moved: Vec<String> = bytes
                    .iter()
                    .filter(|(_, b)| *b > 0)
                    .map(|(p, b)| format!("{} {:.2} MB", p.label(), *b as f64 / np / (1024.0 * 1024.0)))
                    .collect();
                if !moved.is_empty() {
                    line(
                        &mut diag,
                        "GUEST CPU, bytes moved per frame",
                        &format!(
                            "{} | a phase moving tens of MB a frame is the cost, whatever it \
                             times at",
                            moved.join(", ")
                        ),
                    );
                }
                // >>> AND NOW THE TIME, WHICH THIS ENGINE COULD NEVER REPORT BEFORE.
                //
                // The comment above is still true about why bytes are counted unconditionally,
                // but the clock half is no longer missing: `perf::set_clock` hands the runtime
                // `performance.now()`, so the same phases the desktop profiler splits are split
                // here too, on the engine that actually pays for them. MEASURED before this
                // existed: the browser's host-call bucket is 46% of a frame at 6.3 us a call
                // against the desktop's 1.58 us for the SAME handler work - so a phase's share
                // here is nothing like its share there, and reading the desktop's ranking as if
                // it were the browser's is how the previous two attempts at this path were
                // aimed. Gated on `VITASLOP_PERF` like every other clock read.
                if vitaslop_runtime::perf::enabled() {
                    let timed: Vec<String> = vitaslop_runtime::perf::Phase::all()
                        .iter()
                        .map(|p| (p, vitaslop_runtime::perf::read(*p)))
                        // A COUNT-ONLY phase (`perf::note_hit`) has no time and is still the
                        // reading - filtering on `ns` alone dropped exactly the rows whose
                        // point is a rate.
                        .filter(|(_, (ns, hits, _))| *ns > 0 || *hits > 0)
                        .map(|(p, (ns, hits, _))| {
                            format!(
                                "{} {:.2} ms/frame over {:.0} entries",
                                p.label(),
                                ns as f64 / 1.0e6 / np,
                                hits as f64 / np,
                            )
                        })
                        .collect();
                    let holders = vitaslop_runtime::perf::snaps_waits_by_holder();
                    if !holders.is_empty() {
                        let h: Vec<String> = holders
                            .iter()
                            .map(|(l, ms, n)| format!("{l} {:.2} ms/frame over {:.1} waits", ms / np, *n as f64 / np))
                            .collect();
                        line(
                            &mut diag,
                            "SNAPSHOT LOCK, waits by HOLDER",
                            &format!(
                                "{} | the line that HELD the snapshot cache when a take found it busy                                  (the waiter's cost is `snapshot-cache lock WAIT` in the phase table)",
                                h.join(", ")
                            ),
                        );
                    }
                    if !timed.is_empty() {
                        line(
                            &mut diag,
                            "GUEST CPU, phase TIME per frame",
                            &format!(
                                "{} | these are INSIDE the host-call bucket, so compare them \
                                 against its ms, not against the frame",
                                timed.join(", ")
                            ),
                        );
                    }
                    // >>> HOW OFTEN THE HOST REACHED INTO GUEST MEMORY, which is the number
                    // that names a whole CLASS of defect on sight and needs no clock.
                    //
                    // A `dyn GuestMemory` access is a bounds check and a virtual call, and
                    // here it crosses into a SharedArrayBuffer view. A structure read one
                    // word at a time and the same structure read in one block move identical
                    // bytes and differ by tens of times in cost, so the byte counters above
                    // are blind to the difference and so is a phase timer that has not been
                    // split finely enough. WORD READS PER DRAW is the tell: it should be
                    // near zero, and every time it is not, something is looping over a
                    // structure a word at a time.
                    let (words, bulk) = vitaslop_runtime::perf::guest_accesses_total();
                    let draws = np.max(1.0);
                    let (many_calls, many_ranges) = browser_sched::bulk_many_totals();
                    let many_calls_w = many_calls - many_calls_at_window_start;
                    let many_ranges_w = many_ranges - many_ranges_at_window_start;
                    many_calls_at_window_start = many_calls;
                    many_ranges_at_window_start = many_ranges;
                    let (pf_fetched, pf_skipped) = vitaslop_runtime::perf::prefetch_ranges();
                    let pf_fetched_w = pf_fetched - pf_fetched_at_window_start;
                    let pf_skipped_w = pf_skipped - pf_skipped_at_window_start;
                    pf_fetched_at_window_start = pf_fetched;
                    pf_skipped_at_window_start = pf_skipped;
                    let total_wraps = vitaslop_runtime::perf::epoch_wraps();
                    let epoch_wraps_window = total_wraps - epoch_wraps_at_window_start;
                    epoch_wraps_at_window_start = total_wraps;
                    let total_rebases = vitaslop_runtime::perf::epoch_rebases();
                    let epoch_rebases_window = total_rebases - epoch_rebases_at_window_start;
                    epoch_rebases_at_window_start = total_rebases;
                    line(
                        &mut diag,
                        "GUEST CPU, guest-memory accesses per frame",
                        &format!(
                            "{:.0} single-WORD reads, {:.0} bulk reads, {:.1} batched crossings carrying {:.0} ranges (the flip-time prefetch \
                             fetched {:.0} and left {:.0} to the caches) - a word count that \
                             scales with DRAWS is a structure being read a word at a time{}",
                            words as f64 / draws,
                            bulk as f64 / draws,
                            many_calls_w as f64 / draws,
                            many_ranges_w as f64 / draws,
                            pf_fetched_w as f64 / draws,
                            pf_skipped_w as f64 / draws,
                            // >>> ...UNLESS THE PROFILER IS ON, IN WHICH CASE MOST OF THEM ARE
                            // ITS OWN. `vita::dispatch`'s call-site attribution walks up to
                            // FORTY words of the guest stack per host call to find the caller,
                            // which on a race is ~31 word reads a draw - a clean, stable,
                            // per-draw number that looks exactly like the defect this line
                            // exists to name, and is the instrument
                            // ([[vitaslop-instrument-failure-imitating-its-subject]]). Read
                            // this line from a run WITHOUT debug capture.
                            if debug_capture {
                                " | DEBUG CAPTURE IS ON and the call-site profiler scans up to \
                                 40 stack words per host call - most of this count is the \
                                 INSTRUMENT, not the engine"
                            } else {
                                ""
                            },
                        ),
                    );
                    // >>> AND WHO MAKES THE WORD READS. The count above says a structure is
                    // being read a word at a time; this says which phase holds it. A word read
                    // is a boundary crossing (`copy_range`), and a crossing is what a phone
                    // pays for - the desktop prices one at ~0.16 us and hides a few thousand
                    // of them in a frame. Nested scopes double-count (see `perf::WORD_BY_PHASE`),
                    // so read a child's share out of its parent rather than summing the rows.
                    {
                        let mut rows: Vec<(u64, &'static str)> = vitaslop_runtime::perf::Phase::all()
                            .into_iter()
                            .map(|ph| (vitaslop_runtime::perf::word_reads(ph), ph.label()))
                            .filter(|(w, _)| *w > 0)
                            .collect();
                        rows.sort_by_key(|a| std::cmp::Reverse(a.0));
                        let text = rows
                            .iter()
                            .take(10)
                            .map(|(w, l)| format!("{:.1} {l}", *w as f64 / draws))
                            .collect::<Vec<_>>()
                            .join(", ");
                        line(&mut diag, "GUEST CPU, single-WORD reads per frame by phase", &text);
                    }
                    // >>> AND HOW OFTEN THE GUEST-STORE EPOCH WRAPPED IN THIS WINDOW, because
                    // a wrap is a CLIFF and the byte counter above only shows its average.
                    //
                    // Every wrap drops every texture stamp, so the next use of each retained
                    // snapshot copies the whole texture across the guest boundary to compare
                    // it. One wrap costs the working set; spread over the window it reads as a
                    // small per-draw cost with no cause. See `perf::EPOCH_WRAPS`.
                    line(
                        &mut diag,
                        "GUEST CPU, guest-store epoch wraps",
                        &format!(
                            "{} in this window ({:.2} per presented frame) - each one drops every snapshot stamp, so the whole texture working set is re-compared over the frames that follow",
                            epoch_wraps_window,
                            epoch_wraps_window as f64 / draws,
                        ),
                    );
                    line(
                        &mut diag,
                        "GUEST CPU, guest-store epoch renumberings",
                        &format!(
                            "{} in this window - each one is a wrap AVOIDED by handing back the unused low half of the range",
                            epoch_rebases_window,
                        ),
                    );
                    // >>> AND WHICH PHASE THEY WERE IN. The total names the class; this names
                    // the line. Nested scopes double count (an inner phase's reads are in its
                    // parent's row too), so read a child out of its parent rather than summing
                    // the row - and the difference between this table's largest row and the
                    // total above is the reads that happen in no named phase at all, which is
                    // where the last search has to go.
                    let mut rows: Vec<(&'static str, u64)> = vitaslop_runtime::perf::Phase::all()
                        .iter()
                        .map(|p| (p.label(), vitaslop_runtime::perf::word_reads(*p)))
                        .filter(|(_, n)| *n > 0)
                        .collect();
                    rows.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
                    if !rows.is_empty() {
                        line(
                            &mut diag,
                            "GUEST CPU, single-WORD reads by phase, per frame",
                            &format!(
                                "{} | NESTED SCOPES DOUBLE COUNT; what these do not account for is in no named phase",
                                rows.iter()
                                    .map(|(l, n)| format!("{l} {:.0}", *n as f64 / draws))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ),
                        );
                    }
                    // >>> AND THE HOST CALLS RANKED BY TIME, which closes the frame.
                    //
                    // The phases above are the parts of the handler someone thought to name;
                    // MEASURED, they account for about half of the host-call bucket, and the
                    // rest was attributed to nothing at all. The browser has always been able
                    // to rank selectors by TIME (`host_calls_by_ms`) and has only ever
                    // reported them by COUNT, which answers a different question - a NID called
                    // a million times cheaply and one called twice for a millisecond look the
                    // same in a count and need opposite fixes.
                    let by_ms = browser_sched::host_calls_by_ms(8);
                    if !by_ms.is_empty() {
                        let named: Vec<String> = {
                            let h = sched.host.lock().unwrap();
                            by_ms
                                .iter()
                                .map(|(sel, calls, ms)| {
                                    let name = match h.import_at(*sel) {
                                        Some((_, func_nid)) => {
                                            let n = vitaslop_runtime::nid::name(func_nid);
                                            if n.is_empty() || n == "?" {
                                                format!("{func_nid:#010x}")
                                            } else {
                                                n.to_string()
                                            }
                                        }
                                        None => format!("selector {sel}"),
                                    };
                                    format!(
                                        "{name} {:.2} us each over {calls} calls ({:.0} ms)",
                                        if *calls == 0 { 0.0 } else { ms * 1000.0 / *calls as f64 },
                                        ms,
                                    )
                                })
                                .collect()
                        };
                        // CUMULATIVE since the run started, and said so: `hostcalls` keeps
                        // running totals and there is no per-window baseline here. The
                        // us/call and the RANK are what this line is for and neither
                        // depends on the divisor; dividing a run total by a window's frame
                        // count would have printed a per-frame figure that is simply wrong.
                        line(
                            &mut diag,
                            "GUEST CPU, top host calls by TIME (cumulative, whole run)",
                            &named.join(", "),
                        );
                    }
                    // Per WINDOW, like the byte counters above: a running total looks like a
                    // per-frame figure that keeps climbing, which reads as a leak.
                    vitaslop_runtime::perf::reset();
                }
                // The single worst present of the window, with ITS OWN counters. A mean over
                // frames that differ by 2.5x in draw count describes none of them - and when they
                // do NOT differ, saying so beats printing the same counters again.
                worst_line(
                    &mut diag,
                    "BUILD, the single WORST frame of the window",
                    &format!(
                        "{:.1} ms over {} draws, of which {:.1} ms WAITING on async pipeline creation",
                        s.worst_build_ms, s.worst_draws, s.worst_pipe_wait_ms
                    ),
                    &s.worst_work.line(1),
                    &build_mean,
                );
                worst_line(
                    &mut diag,
                    "ENCODE, the single WORST frame of the window",
                    // The phase split of THAT frame, next to its millisecond cost. When the
                    // counters match the window mean exactly - which is when an outlier is most
                    // puzzling - this is the only line that says which half of encode grew.
                    &format!(
                        "{:.1} ms over {} draws (prepare {:.1} + upload {:.1} [arena {:.1} = create {:.1} + write {:.1}, ubo-bg {:.1}] + pass {:.1} + CHAIN {:.1})",
                        s.worst_encode_ms,
                        s.worst_encode_draws,
                        s.worst_enc_phases.prepare_ms,
                        s.worst_enc_phases.upload_ms,
                        s.worst_enc_phases.arena_ms,
                        s.worst_enc_phases.arena_create_ms,
                        s.worst_enc_phases.arena_write_ms,
                        s.worst_enc_phases.ubo_bg_ms,
                        s.worst_enc_phases.pass_ms,
                        // The residual - see the window line for why it is printed. It is the
                        // whole of this frame on the device run that prompted it.
                        (s.worst_encode_ms
                            - (s.worst_enc_phases.prepare_ms
                                + s.worst_enc_phases.upload_ms
                                + s.worst_enc_phases.pass_ms))
                            .max(0.0),
                    ),
                    &s.worst_enc_work.line(1),
                    &encode_mean,
                );
                // What the decoder spent its bytes on, cumulative for the run. This decides
                // whether a compressed upload path is worth building - see `decode_by_format`.
                line(
                    &mut diag,
                    "TEXTURE DECODE by format, cumulative for the run",
                    &vitaslop_runtime::render::decode_by_format_line(),
                );
                // WHICH host calls, when the profiler is on. The count and the total cost are
                // already in the status line; neither says which NIDs they are, and the only way
                // to spend less at the boundary is to cross it fewer times. Cumulative from
                // boot, so two readings a known number of frames apart give calls per frame.
                //
                // LAST, because it is the longest by far - so the shorter lines are readable on a
                // phone without scrolling past a 25-entry histogram to reach them.
                // The EXPENSIVE instruments, only when the run was started with debug capture on.
                //
                // # Why this is a decision made before the run, and never automatic
                // Per-call timing and the call-site profiler each roughly double a frame's cost
                // on a phone: the first reads the clock twice per host call, the second scans the
                // guest stack once. An earlier version of this sampled them automatically - on
                // for one window in eight - which is cheaper but is still profiling machinery
                // running in a production run by default, deciding for the user that a permanent
                // eighth of their frame budget belongs to diagnostics. It does not. Debug capture
                // is asked for, or it does not happen.
                // >>> WHICH HOST CALLS THE ESTIMATE IS MADE OF, ON ANY RUN.
                //
                // The perf line says host calls are 35-40% of the emulator thread's frame. That
                // number decides WHERE the work goes and cannot say WHICH calls, and the per-NID
                // ranking that could was filled only under debug capture - a run with a cable,
                // on a machine that is not the target. The sampler already times one call in
                // ~33, so charging each sample to its own selector prices the boundary on the
                // phone's own untimed run for nothing extra.
                //
                // ESTIMATED, and it says so on every row: a row is one selector's samples
                // scaled by that selector's own sampling rate, so a rare NID stands on very few
                // samples and the count is printed to make that visible. Ranked by estimated
                // ms, with us/call beside it, because a NID crossed often and cheaply and a NID
                // crossed rarely and expensively need opposite fixes.
                {
                    let rows: Vec<String> = {
                        let host = sched.host.lock().unwrap();
                        browser_sched::take_host_calls_by_sampled_ms_window(12)
                            .into_iter()
                            .map(|(sel, calls, ms, samples, words, bulk)| {
                                let name = match host.import_at(sel) {
                                    Some((_, func_nid)) => {
                                        let n = vitaslop_runtime::nid::name(func_nid);
                                        if n.is_empty() || n == "?" {
                                            format!("{func_nid:#010x}")
                                        } else {
                                            n.to_string()
                                        }
                                    }
                                    None => format!("selector {sel}"),
                                };
                                // `w`/`b` = single-word / bulk guest reads PER CALL: each is a
                                // `copy_range` crossing, so a handler with w>4 is reading a
                                // structure a word at a time.
                                format!(
                                    "~{ms:>8.0} ms {:>7.2} us/call x{calls:<9} ({samples} sampled, w{words:.1} b{bulk:.1}/call) {name}",
                                    if calls > 0 { ms * 1000.0 / calls as f64 } else { 0.0 }
                                )
                            })
                            .collect()
                    };
                    if !rows.is_empty() {
                        line(
                            &mut diag,
                            "HOST CALLS by ESTIMATED TIME, THIS WINDOW (sampled ~1 call in 33 \
                             and scaled per selector - a row with few samples is a weak \
                             row; a cumulative ranking on this title would be a ranking \
                             of its boot)",
                            &rows.join("\n"),
                        );
                    }
                }
                if debug_capture {
                    let (calls, total, handler, marshal) = browser_sched::host_call_split();
                    // >>> THE ESTIMATOR, PRICED AGAINST THE THING IT ESTIMATES.
                    //
                    // The running line's `~N ms` is a 1-in-32 sample, and on an untimed run
                    // there is nothing to check it against - which is exactly the run it is for.
                    // A timed run has the true total, so it prints the error here and the claim
                    // stops being an assumption. Host calls differ by more than an order of
                    // magnitude in cost, so this is the number that says whether sampling them
                    // uniformly is sound; a large error here means the running line's estimate
                    // must not be read as a measurement.
                    let (est, est_n) = browser_sched::host_call_estimate();
                    if total > 0.0 && est_n > 0 {
                        line(
                            &mut diag,
                            "HOST-CALL ESTIMATOR, checked against the timed total",
                            &format!(
                                "the 1-in-32 sample estimates {est:.0} ms from {est_n} timed \
                                 calls against {total:.0} ms actually measured over {calls} - \
                                 an error of {:+.1}%. This is the accuracy of the `~N ms` on \
                                 the running line of an UNTIMED run, which is the only place \
                                 the host-call share of a device frame comes from.",
                                (est - total) * 100.0 / total,
                            ),
                        );
                    }
                    line(
                        &mut diag,
                        "HOST CALLS, handler vs marshalling, cumulative",
                        &format!(
                            "{calls} timed, {total:.0} ms ({:.2} us/call) = \
                             {handler:.0} ms handler + {marshal:.0} ms register marshalling \
                             ({:.0}% marshalling). NOTE debug capture inflates the frame cost; \
                             the RATIO is the reading, not the total.",
                            if calls > 0 { total * 1000.0 / calls as f64 } else { 0.0 },
                            if total > 0.0 { marshal * 100.0 / total } else { 0.0 },
                        ),
                    );
                    // >>> AND BY TIME, NOT ONLY BY COUNT. A count ranks how OFTEN the
                    // boundary is crossed; it cannot rank what the crossings COST, and two
                    // NIDs called equally often can differ by an order of magnitude in what
                    // they do. This is the reading that decides whether a host call is
                    // worth inlining into the guest, and until now it existed only on the
                    // desktop - which is not the machine whose numbers matter
                    // ([[vitaslop-desktop-cannot-price-a-count-win]]).
                    {
                        let host = sched.host.lock().unwrap();
                        let rows: Vec<String> = browser_sched::host_calls_by_ms(12)
                            .into_iter()
                            .map(|(sel, calls, ms)| {
                                let name = match host.import_at(sel) {
                                    Some((_, func_nid)) => {
                                        let n = vitaslop_runtime::nid::name(func_nid);
                                        if n.is_empty() || n == "?" {
                                            format!("{func_nid:#010x}")
                                        } else {
                                            n.to_string()
                                        }
                                    }
                                    None => format!("selector {sel}"),
                                };
                                format!(
                                    "{ms:>9.0} ms {:>7.2} us/call x{calls:<9} {name}",
                                    if calls > 0 { ms * 1000.0 / calls as f64 } else { 0.0 }
                                )
                            })
                            .collect();
                        if !rows.is_empty() {
                            line(
                                &mut diag,
                                "HOST CALLS by TIME, cumulative (debug capture inflates the \
                                 totals; the SHARES and the us/call ordering are the reading)",
                                &rows.join("\n"),
                            );
                        }
                    }
                    line(&mut diag, "HOST CALLS by NID, cumulative", &vitaslop_runtime::vita::call_sites_report(20));
                }
                // LAST, and only when there is one: anything the run reported at WARN or ERROR.
                // A `WebGPU uncaptured error`, a dropped draw or a renderer fallback each turn a
                // silent wrong picture into a named one, and on a phone the console they were
                // written to does not exist. Nothing is printed when the run is clean, so a
                // healthy panel is not made longer by the instrument.
                //
                // It sits at the BOTTOM so that a hand-copied panel truncated by a clipboard
                // limit loses warnings rather than measurements - see the note where the other
                // sections begin.
                // STATUS: what the run DID, as opposed to what went wrong with it. Its own
                // section because a warning is a claim that something is broken and owed a fix,
                // and mixing a frame-shape trace in with that made both unreadable.
                if let Some(status) = crate::logging::page_status_report() {
                    line(&mut diag, "STATUS (not defects)", &status);
                }
                if let Some(log) = crate::logging::page_log_report() {
                    line(&mut diag, "WARNINGS AND ERRORS (each one is a fix we owe)", &log);
                }
                report.emit("diag", &diag);
                cpu_ms = 0.0;
                cpu_frames = 0;
                worst_cpu = (0.0, 0, 0, 0);
                fuel_win = 0;
                hc_win_ms = 0.0;
                hc_win_est_ms = 0.0;
                hc_win_calls = 0;
                hc_win_samples = 0;
                render_ms = 0.0;
                presents = 0;
            }
        }
    }
}

/// Entry point the page calls with the target `<canvas>`. Runs the cube CPU pass,
/// reports timings, then starts WebGPU playback of the captured frames. Returns a
/// short status string (also useful for the page to display).
#[wasm_bindgen]
pub async fn run(canvas: JsValue) -> Result<String, JsValue> {
    crate::logging::install_panic_hook();
    let canvas: HtmlCanvasElement = canvas.dyn_into()?;

    let cpu = run_cube_scheduled().await?;
    let status = format!(
        "cube ran on browser JSPI scheduler ({}): {} scenes captured, transpile {:.1} ms, {} frames in {:.1} ms ({:.0} us/frame)",
        cpu.report,
        cpu.scenes.len(),
        cpu.transpile_ms,
        FRAMES,
        cpu.run_ms,
        cpu.run_ms * 1000.0 / FRAMES as f64,
    );
    logging::note(&status);

    let playback = Playback::new(canvas, cpu.scenes).await?;
    // The surface description joins the status, which is the line a headless harness reads and
    // prints. Without it a run that presents 60 transparent frames a second reports exactly
    // what a correct run reports.
    let status = format!("{status}; rendering on {}", playback.describe);
    start_raf_loop(playback);
    Ok(status)
}

/// What one span of the render worker's own work contained - taken at the span's start and
/// differenced by [`stall_note`] at its end.
#[derive(Clone, Copy)]
struct StallMark {
    t: f64,
    enc: vitaslop_platform::gpu::EncodeWork,
    build: (f64, f64, f64),
}

impl StallMark {
    fn now() -> Self {
        Self {
            t: RttWriteback::now_ms(),
            enc: vitaslop_platform::gpu::run_encode_work(),
            build: vitaslop_platform::gpu::peek_pipeline_build_split(),
        }
    }
}

/// What one frame's span DID, for the slowest-frames list: only the counters that moved, so a
/// hitch reads as "pipelines 3 (ours 22 module 41 create 30)" or "smp w1 48 w2 3" at a glance.
/// `busy_*` are the guest workers' cumulative busy microseconds at the span's ends.
fn frame_contents(m: &StallMark, busy_prev: &[u64], busy_now: &[u64]) -> String {
    use std::fmt::Write;
    let e = vitaslop_platform::gpu::run_encode_work();
    let b = vitaslop_platform::gpu::peek_pipeline_build_split();
    let d = |a: u64, z: u64| a.saturating_sub(z);
    let f = |a: f64, z: f64| (a - z).max(0.0);
    let mut s = String::new();
    let pipes = d(e.pipelines_built, m.enc.pipelines_built);
    if pipes > 0 {
        let _ = write!(
            s,
            "pipelines {pipes} (ours {:.0} module {:.0} create {:.0} ms, async {} unwarmed {}) ",
            f(b.0, m.build.0),
            f(b.1, m.build.1),
            f(b.2, m.build.2),
            d(e.pipelines_async, m.enc.pipelines_async),
            d(e.pipelines_unwarmed, m.enc.pipelines_unwarmed)
        );
    }
    let tex = d(e.tex_uploaded, m.enc.tex_uploaded);
    if tex > 0 {
        let _ = write!(
            s,
            "tex {tex} ({} KB, gpu-enc {} of them ETC2 {}) ",
            d(e.tex_upload_bytes, m.enc.tex_upload_bytes) / 1024,
            d(e.tex_encoded_on_gpu, m.enc.tex_encoded_on_gpu),
            d(e.tex_etc2_encoded, m.enc.tex_etc2_encoded)
        );
    }
    for (name, n) in [
        ("tex-created", d(e.textures_created, m.enc.textures_created)),
        ("rtt-created", d(e.rtt_created, m.enc.rtt_created)),
        ("snapshots", d(e.rtt_snapshots, m.enc.rtt_snapshots)),
        ("buffers", d(e.buffers_created, m.enc.buffers_created)),
    ] {
        if n > 0 {
            let _ = write!(s, "{name} {n} ");
        }
    }
    let _ = write!(
        s,
        "passes {} draws {}",
        d(e.passes, m.enc.passes),
        d(e.draw_calls, m.enc.draw_calls)
    );
    if !busy_now.is_empty() && busy_prev.len() == busy_now.len() {
        s.push_str(" | smp busy");
        for (w, (a, z)) in busy_now.iter().zip(busy_prev).enumerate() {
            let _ = write!(s, " w{} {:.0}", w + 1, a.saturating_sub(*z) as f64 / 1000.0);
        }
        s.push_str(" ms");
    }
    s
}

/// >>> A STALL MUST NAME ITS CONTENTS. A present or early batch that takes over half a second
/// outside a load is a lost frame the pacer cannot hide, and the SMP trace can only say WHICH
/// span stalled (P, k), not what was in it. This prints the span's own work: pipelines and
/// modules built, OUR translation vs the browser's compile vs pipeline creation, textures
/// uploaded / transcoded on the GPU, render targets created, draws. A span that is long with
/// all of these near zero is waiting on work submitted EARLIER - the GPU process draining.
fn stall_note(what: &str, m: &StallMark) {
    let ms = RttWriteback::now_ms() - m.t;
    if ms < 500.0 {
        return;
    }
    let e = vitaslop_platform::gpu::run_encode_work();
    let b = vitaslop_platform::gpu::peek_pipeline_build_split();
    let d = |a: u64, z: u64| a.saturating_sub(z);
    let f = |a: f64, z: f64| (a - z).max(0.0);
    web_sys::console::warn_1(&JsValue::from_str(&format!(
        "STALL f{} {what} {ms:.0} ms: pipelines {} (variant {}), build ms ours {:.0} module {:.0} \
         create {:.0}, async {} unwarmed {}; tex up {} ({} KB, compressed {}, gpu-enc {}, refused {}), tex created {}, \
         rtt created {}, snapshots {}, buffers {} ({} KB in {} writes), passes {}, draws {}",
        vitaslop_runtime::sched::current_frame(),
        d(e.pipelines_built, m.enc.pipelines_built),
        d(e.pipelines_built_variant, m.enc.pipelines_built_variant),
        f(b.0, m.build.0),
        f(b.1, m.build.1),
        f(b.2, m.build.2),
        d(e.pipelines_async, m.enc.pipelines_async),
        d(e.pipelines_unwarmed, m.enc.pipelines_unwarmed),
        d(e.tex_uploaded, m.enc.tex_uploaded),
        d(e.tex_upload_bytes, m.enc.tex_upload_bytes) / 1024,
        d(e.tex_uploaded_compressed, m.enc.tex_uploaded_compressed),
        d(e.tex_encoded_on_gpu, m.enc.tex_encoded_on_gpu),
        d(e.tex_gpu_encode_refused, m.enc.tex_gpu_encode_refused),
        d(e.textures_created, m.enc.textures_created),
        d(e.rtt_created, m.enc.rtt_created),
        d(e.rtt_snapshots, m.enc.rtt_snapshots),
        d(e.buffers_created, m.enc.buffers_created),
        d(e.buffer_bytes, m.enc.buffer_bytes) / 1024,
        d(e.buffer_writes, m.enc.buffer_writes),
        d(e.passes, m.enc.passes),
        d(e.draw_calls, m.enc.draw_calls),
    )));
}

impl LivePlayback {
    /// >>> THE PIPELINES THIS FRAME NEEDS, CREATED ASYNC - see `GxmRenderer::warm_pipelines`
    /// >>> for why and `VITASLOP_ASYNC_PIPELINES` for the arm back.
    ///
    /// Returns `None` when a present should be DECLINED instead (`may_defer`): some compile it
    /// started is still running. Otherwise the milliseconds waited for them - they are then
    /// all installed and the frame encodes finding each in the cache.
    ///
    /// # Waiting for them stalled the GUEST, which the synchronous creates never did
    /// A synchronous `createRenderPipeline` returns to this worker at once - the browser
    /// compiles it in the GPU process, where it holds the queue, not the emulation. Awaiting
    /// the async promise instead parked THIS thread for the whole compile, 200-300 ms a batch
    /// on the phone, and the guest waited behind it: a fighting title (phone, same bundle and warm cache)
    /// 95.5% mean / p10 87 awaiting, 98.2% / p10 97 with `VITASLOP_ASYNC_PIPELINES=0` - 9-11 s
    /// of the 100 s run spent in these waits. A Vita has no compile to wait for; the frame it
    /// cannot draw yet is the one to lose, as a GPU backlog loses one (`gpu_budget_skips`).
    /// So the compiles stay in flight ACROSS presents and a present that would wait for them
    /// is declined - its offscreen scenes carried like any declined present's
    /// (`carry_unpresented`) - while a pipeline IT draws with is compiling, for up to
    /// `pipe_defer_max_ms`, after which it waits.
    /// `VITASLOP_PIPELINE_DEFER=0` is the arm back (always wait). The early batch always
    /// waits: its targets are read back by the guest.
    ///
    /// A wait over 50 ms is noted on the console with its pipeline count. The present's
    /// `build` phase CONTAINS the wait, and a phone dump read `build 73.3 ms` over 54 draws
    /// with every build counter near zero - the wait was the browser compiling a new fight's
    /// pipelines, unnamed. The panel names it.
    async fn warm_pipelines(
        &mut self,
        built: &[vitaslop_platform::gpu::RenderScene],
        what: &str,
        may_defer: bool,
    ) -> Option<f64> {
        let mut warm = self.gxm.warm_pipelines(&self.device, built);
        warm.map_futures(settle_timed);
        self.pipes_in_flight.absorb(warm);
        if !self.pipes_in_flight.is_empty() {
            let ready = self.pipes_in_flight.take_ready();
            self.gxm.install_pipelines(ready);
        }
        // Only a compile THIS frame draws with holds it; the rest stay in flight for their own.
        if self.pipes_in_flight.is_empty() || (may_defer && pipeline_defer_on() && !self.gxm.frame_waits_on_compile()) {
            self.pipe_defer_since = 0.0;
            return Some(0.0);
        }
        let t_now = RttWriteback::now_ms();
        if self.pipe_defer_since == 0.0 {
            self.pipe_defer_since = t_now;
        }
        if may_defer && pipeline_defer_on() && t_now - self.pipe_defer_since < pipe_defer_max_ms() {
            self.pipe_defer_skips_total += 1;
            return None;
        }
        self.pipe_defer_since = 0.0;
        self.pipe_defer_waits += 1;
        let n = self.pipes_in_flight.len();
        let t = RttWriteback::now_ms();
        let ready = std::mem::take(&mut self.pipes_in_flight).wait().await;
        self.gxm.install_pipelines(ready);
        let ms = RttWriteback::now_ms() - t;
        if ms > 50.0 {
            web_sys::console::log_1(&JsValue::from_str(&format!(
                "[pipelines] f{} {what}: waited {ms:.0} ms for {n} async pipeline(s)",
                vitaslop_runtime::sched::current_frame()
            )));
        }
        Some(ms)
    }

    fn take_present_span(&mut self) -> [f64; 5] {
        std::mem::take(&mut self.present_span)
    }

    fn pipeline_defer_report(&self) -> (u64, u64, usize) {
        (self.pipe_defer_skips_total, self.pipe_defer_waits, self.pipes_in_flight.len())
    }
}

/// >>> WHEN AN ASYNC PIPELINE REALLY SETTLED, AND WHEN THE PRESENT LOOP FOUND OUT.
///
/// One new pipeline froze the display 170-310 ms on a DESKTOP (a fighting title's fight, 16-18 declined
/// presents), which is implausible as compile time on that GPU. The loop only learns of a
/// settled promise when it next polls, and the promise only settles when this worker's event
/// loop runs the browser's reply - so the two are measured apart: a spawned task awaits the
/// compile and stamps it (`settle`), and the wrapper the loop polls stamps the moment the loop
/// saw it (`seen`). Both from the compile's start, in ms.
struct SettleTimes {
    settle: Vec<f64>,
    seen: Vec<f64>,
    /// The slowest compiles by pair key, `(ms, key)` - which pairs are the expensive ones.
    slowest: Vec<(f64, u64)>,
}

thread_local! {
    static SETTLE_TIMES: std::cell::RefCell<SettleTimes> =
        const { std::cell::RefCell::new(SettleTimes { settle: Vec::new(), seen: Vec::new(), slowest: Vec::new() }) };
}

fn settle_timed(key: u64, fut: vitaslop_platform::gpu::PipeFuture) -> vitaslop_platform::gpu::PipeFuture {
    use std::cell::RefCell;
    use std::rc::Rc;
    type Slot = (Option<Result<wgpu::RenderPipeline, String>>, Option<std::task::Waker>);
    let t0 = RttWriteback::now_ms();
    let cell: Rc<RefCell<Slot>> = Rc::new(RefCell::new((None, None)));
    let c2 = cell.clone();
    wasm_bindgen_futures::spawn_local(async move {
        let r = fut.await;
        let ms = RttWriteback::now_ms() - t0;
        SETTLE_TIMES.with(|s| {
            let mut s = s.borrow_mut();
            s.settle.push(ms);
            s.slowest.push((ms, key));
            s.slowest.sort_by(|a, b| b.0.total_cmp(&a.0));
            s.slowest.truncate(10);
        });
        let waker = {
            let mut c = c2.borrow_mut();
            c.0 = Some(r);
            c.1.take()
        };
        if let Some(w) = waker {
            w.wake();
        }
    });
    Box::pin(std::future::poll_fn(move |cx| {
        let mut c = cell.borrow_mut();
        match c.0.take() {
            Some(r) => {
                SETTLE_TIMES.with(|s| s.borrow_mut().seen.push(RttWriteback::now_ms() - t0));
                std::task::Poll::Ready(r)
            }
            None => {
                c.1 = Some(cx.waker().clone());
                std::task::Poll::Pending
            }
        }
    }))
}

/// `settle` and `seen` as "n, p50/p90/max" lines, for the PIPELINE DEFER panel.
fn settle_times_line() -> String {
    SETTLE_TIMES.with(|s| {
        let s = s.borrow();
        let q = |v: &[f64]| {
            if v.is_empty() {
                return "none".to_string();
            }
            let mut v = v.to_vec();
            v.sort_by(f64::total_cmp);
            let at = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
            format!("n {} p50 {:.0} p90 {:.0} max {:.0} ms", v.len(), at(0.5), at(0.9), v[v.len() - 1])
        };
        let slow: Vec<String> = s.slowest.iter().map(|(ms, k)| format!("{k:016x} {ms:.0}")).collect();
        let (built, rebuilt) = vitaslop_platform::gpu::pipe_rebuilds();
        format!(
            "compile SETTLED {} | the present loop SAW it {} | slowest pairs (ms): {} | pipelines built this process {built}, of them an IDENTICAL key built before {rebuilt}",
            q(&s.settle),
            q(&s.seen),
            slow.join(", ")
        )
    })
}

/// The longest a run of declined presents may wait on compiles before the present awaits them.
///
/// A COUNT of declines was the first bound and it was wrong: a menu that introduces shaders
/// every few frames never empties the in-flight set, and 60 declines in a row forced 518-650 ms
/// waits (phone, a golf title, job 013) on compiles that were landing on their own. What the bound
/// exists for is a compile that NEVER lands (a lost promise, a device that stopped answering),
/// which a picture held for this long names; a phone compile batch measured up to ~1.1 s.
///
/// >>> 100 MS, NOT 3 S: EVERY DECLINED PRESENT IS A FRAME NOBODY SEES. With 3 s the guest ran on
/// through a whole compile batch and the picture JUMPED ahead when it landed - a fighting title's pre-fight
/// intro skipped 40 frames in one 1.1 s compile on the phone and the user saw the game "fast
/// forwarding". MEASURED on the phone, same bundle, 3 s vs 100 ms: a fighting title's worst gap 1.1 s / 40
/// skipped vs 615 ms / 3; a golf title 11.5 s / 80 vs 6.0 s / 2; a football title 5.3 s / 27 vs 4.1 s / 2 - with
/// the TOTAL frozen time unchanged (32.3 vs 32.3 s, 48.5 vs 47.3 s: compile throughput sets it)
/// and mean speed 1-3.5 points lower, because the game clock now really waits. A Vita never
/// drops a frame to compile; a hitch is the faithful failure, a jump is not.
///
/// >>> AND THEN 0: NOT EVEN 100 MS. A desktop browser on a cold shader cache still declined 74
/// presents across one fighting title's pre-fight intros - ~6 frames skipped per compile batch,
/// a dozen batches - and the user saw the intros "blast right through very fast" (diag,
/// 2026-10-04: 29% of computed frames discarded). A frame that draws with a pipeline still
/// compiling now WAITS for it; a frame that does not is presented without waiting either way
/// (`frame_waits_on_compile`). The cost is a short freeze on a title's first play, which is the
/// failure the title itself would show.
const PIPE_DEFER_MAX_MS_DEFAULT: f64 = 0.0;

/// Every 600 frames, how the frame TAKES went: how many came back EMPTY (no scene to show, so
/// the previous picture stays and the next present renders two frames' worth - a repeat then a
/// jump); how many takes found PENDING scenes at the front of the capture (a scene carried over
/// from an earlier take), and how many of the empty ones followed such a take; and how many
/// took several frames at once (a late present's catch-up).
fn note_take(frame: u64, frames_taken: usize, got: usize, front_pending: usize, left: usize) {
    #[derive(Clone, Copy, Default)]
    struct Tally {
        f0: u64,
        takes: u32,
        empty: u32,
        front: u32,
        empty_after_front: u32,
        multi: u32,
        left_at_empty: u32,
        prev_front: bool,
    }
    thread_local! {
        static T: std::cell::Cell<Tally> = std::cell::Cell::new(Tally::default());
    }
    T.with(|c| {
        let mut t = c.get();
        if t.takes == 0 {
            t.f0 = frame;
        }
        t.takes += 1;
        t.multi += u32::from(frames_taken > 1);
        t.front += u32::from(front_pending > 0);
        if got == 0 {
            t.empty += 1;
            t.left_at_empty += left as u32;
            t.empty_after_front += u32::from(t.prev_front);
        }
        t.prev_front = front_pending > 0;
        if frame >= t.f0 + 600 {
            if t.empty > 0 || t.multi > 0 {
                logging::note(&format!(
                    "[takes] f{}-f{frame}: {} takes, {} EMPTY ({} right after a take with pending scenes at the front; {} scenes left at them), {} with pending at the front, {} multi-frame",
                    t.f0, t.takes, t.empty, t.empty_after_front, t.left_at_empty, t.front, t.multi
                ));
            }
            t = Tally { prev_front: t.prev_front, ..Tally::default() };
        }
        c.set(t);
    });
}

/// Every 120 presented frames, name a stretch in which the speakers went dry for more than
/// 20 ms: `[audio-gap] fA-fB: dry X ms`. The run's underrun total cannot say WHERE it was spent,
/// and the slow-present line (`[late]`) only covers the present itself.
fn note_audio_gaps(frame: u64) {
    thread_local! {
        static MARK: std::cell::Cell<Option<(u64, u32)>> = const { std::cell::Cell::new(None) };
    }
    let Some(under) = audio::ring_underrun_frames() else { return };
    MARK.with(|m| match m.get() {
        Some((f0, u0)) if frame >= f0 + 120 => {
            let dry_ms = f64::from(under.saturating_sub(u0)) / 48.0;
            if dry_ms > 20.0 {
                logging::note(&format!("[audio-gap] f{f0}-f{frame}: dry {dry_ms:.0} ms"));
            }
            m.set(Some((frame, under)));
        }
        Some(_) => {}
        None => {
            let dry_ms = f64::from(under) / 48.0;
            if dry_ms > 20.0 {
                logging::note(&format!("[audio-gap] before f{frame} (boot): dry {dry_ms:.0} ms"));
            }
            m.set(Some((frame, under)));
        }
    });
}

/// `VITASLOP_PIPELINE_DEFER_MAX_MS`: overrides [`PIPE_DEFER_MAX_MS_DEFAULT`]. Every declined
/// present is a frame the guest computed and nobody saw, so a long run of them plays as a jump
/// forward - a fighting title's pre-fight intros skipped 40 frames (0.7 s of animation) in one 1.1 s compile
/// on the phone, and the user reported it as the game "fast forwarding". A short window skips a
/// few frames and then waits, which reads as a hitch instead.
fn pipe_defer_max_ms() -> f64 {
    static MS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        vitaslop_runtime::knobs::var("VITASLOP_PIPELINE_DEFER_MAX_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(PIPE_DEFER_MAX_MS_DEFAULT)
    })
}

/// `VITASLOP_PIPELINE_DEFER=0`: the arm back - a present waits for every pipeline still compiling
/// instead of being declined. See `LivePlayback::warm_pipelines`.
/// Tell the page when the game opens or closes its on-screen keyboard (SceIme), so it can raise
/// the device's own keyboard for the person to type on - a phone has no other. Posts only on a
/// change: `{type: "ime", open}`.
fn ime_panel_changed(open: bool) {
    use std::sync::atomic::{AtomicBool, Ordering};
    static SHOWN: AtomicBool = AtomicBool::new(false);
    if SHOWN.swap(open, Ordering::Relaxed) == open {
        return;
    }
    if let Ok(scope) = js_sys::global().dyn_into::<web_sys::DedicatedWorkerGlobalScope>() {
        let msg = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&msg, &"type".into(), &"ime".into());
        let _ = js_sys::Reflect::set(&msg, &"open".into(), &open.into());
        let _ = scope.post_message(&msg);
    }
}

fn pipeline_defer_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| vitaslop_runtime::knobs::var("VITASLOP_PIPELINE_DEFER").as_deref().map(str::trim) != Ok("0"))
}

impl browser_sched::EarlyCompleter for LivePlayback {
    fn complete<'a>(
        &'a mut self,
        scenes: Vec<Scene>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Vec<(u32, u32, u32, Vec<u8>)>> + 'a>> {
        Box::pin(async move {
            if self.lost.lock().ok().and_then(|s| s.clone()).is_some() {
                return Vec::new();
            }
            let want: std::collections::HashSet<u32> =
                scenes.iter().filter_map(|s| s.color.map(|c| c.data_addr)).collect();
            let (w, h) = (960u32, 544u32);
            if self.scratch.is_none() {
                let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("early-completion-scratch"),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: self.render_format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                self.scratch = Some(tex.create_view(&Default::default()));
            }
            let view = self.scratch.clone().expect("created above");
            let stall_mark = StallMark::now();
            let t_build = RttWriteback::now_ms();
            let built: Vec<_> = scenes.iter().map(|s| self.builder.build(s)).collect();
            self.warm_pipelines(&built, "early batch", false).await;
            self.early.batches += 1;
            self.early.scenes += scenes.len() as u64;
            self.early.draws += built.iter().map(|b| b.draws.len() as u64).sum::<u64>();
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("early-completion") });
            self.gxm.set_offscreen_only(true);
            self.gxm.encode_chain(
                &self.device,
                &self.queue,
                &mut encoder,
                &view,
                &self.depth,
                &built,
                w,
                h,
                w,
                h,
                [0, 0, 0, 0],
                None,
            );
            self.gxm.set_offscreen_only(false);
            // >>> BOUNDED BY WALL CLOCK, NOT BY TURNS. A turn is a MessageChannel post - a few
            // microseconds - so the old `0..2000` gave up after tens of milliseconds, while at a
            // scene load the GPU queue is seconds deep (a baseball title: maps unanswered for 1.3-3.3 s). The
            // guest was then woken onto its allocator's poison, read its ambient probe ONCE, and
            // played ~40 s washed out. The bound only exists for a device that stops answering.
            const EARLY_WAIT_MS: f64 = 10_000.0;
            let t0 = RttWriteback::now_ms();
            let lost = |s: &Self| s.lost.lock().ok().and_then(|l| l.clone()).is_some();
            // Everything that lands while this waits goes back to the caller, which writes a
            // non-batch target's pixels too (see `complete_early_batch`) - dropping them lost a
            // present's copy.
            let mut out = Vec::new();
            // A readback of one of these targets may still be in flight from a present; the
            // capture would skip it, and the guest would be woken with nothing. Let it land -
            // but only when it would be skipped, i.e. every one of the target's ring slots is
            // taken. Waiting on ANY in-flight copy paid the present's whole GPU frame plus a map
            // round trip before this batch was even submitted: MEASURED on the phone (034, a baseball title's
            // pitches) 61-64 ms per early batch, the render thread parked for all of it. A free
            // slot takes the new copy; the older one, landing later, is dropped as stale by its
            // sequence number (`newest_delivered`). `VITASLOP_EARLY_WAIT_ANY=1` is the arm back.
            let wait_any = early_wait_any();
            loop {
                let busy = if wait_any {
                    self.writeback.in_flight.iter().chain(self.writeback.pending.iter()).any(|p| want.contains(&p.0))
                } else {
                    want.iter().any(|a| {
                        self.writeback.in_flight.iter().chain(self.writeback.pending.iter()).filter(|p| p.0 == *a).count()
                            >= usize::from(RttWriteback::RING)
                    })
                };
                if !busy || lost(self) || RttWriteback::now_ms() - t0 > EARLY_WAIT_MS {
                    break;
                }
                for (addr, tw, th, rgba, _) in self.writeback.take() {
                    out.push((addr, tw, th, rgba));
                }
                browser_sched::event_loop_turn().await;
            }
            {
                let mut list = self.gxm.rtt_targets();
                list.extend(self.gxm.rtt_float_targets());
                self.writeback.capture(&self.device, &mut encoder, &list, &scenes);
            }
            // The rig models a slow GPU on EVERY submit that renders the frame's scenes, not
            // only on presents - an early batch is the same passes.
            self.gxm.gpu_burn(&self.device, &mut encoder, self.gpu_burn);
            let t_sub = RttWriteback::now_ms();
            self.early.pre_wait_ms += t_sub - t0;
            // `j`: this batch's build + encode + pre-wait (from `t_build`); `k`: submit to landed.
            smp::trace_w0(b'j', t_build, t_sub);
            if !self.writeback.pending.iter().any(|p| want.contains(&p.0)) {
                self.early.unwaited += 1;
            }
            self.queue.submit([encoder.finish()]);
            self.writeback.begin_map();
            // Wait for the batch's targets to land. Bounded: a map that never resolves (a
            // lost device) must not park the guest forever.
            loop {
                for (addr, tw, th, rgba, _) in self.writeback.take() {
                    out.push((addr, tw, th, rgba));
                }
                let outstanding = self.writeback.in_flight.iter().any(|p| want.contains(&p.0));
                if !outstanding {
                    break;
                }
                if lost(self) || RttWriteback::now_ms() - t0 > EARLY_WAIT_MS {
                    self.early.gave_up += 1;
                    web_sys::console::warn_1(&JsValue::from_str(&format!(
                        "gxm early completion: GAVE UP after {:.0} ms with a batch target's readback \
                         still unanswered - the guest is woken onto guest memory that does not hold \
                         the picture yet",
                        RttWriteback::now_ms() - t0
                    )));
                    break;
                }
                browser_sched::event_loop_turn().await;
            }
            let t_end = RttWriteback::now_ms();
            smp::trace_w0(b'k', t_sub, t_end);
            stall_note(&format!("early batch (build+pre-wait {:.0} ms, submit->landed {:.0} ms, {} scenes)", t_sub - t_build, t_end - t_sub, scenes.len()), &stall_mark);
            self.early.post_wait_ms += t_end - t_sub;
            self.early.worst_ms = self.early.worst_ms.max(t_end - t0);
            out
        })
    }
}
