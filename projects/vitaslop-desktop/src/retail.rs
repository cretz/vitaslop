//! The retail-title desktop path: load an extracted Vita game directory, run it LIVE
//! in a native window, and play it with the keyboard + mouse. This is the native twin
//! of the browser's `run_game` - the same decrypt -> link -> transpile -> preemptive
//! scheduler -> general GXM->WebGPU render pipeline, wrapped in a winit window instead
//! of a canvas. The guest is stepped one display frame per 1/60 s of wall time with
//! real input injected through the `World` seam, so menus (touch, via the mouse) and
//! gameplay (buttons, via the keyboard/gamepad) reach the guest exactly as on hardware.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use vitaslop_native::{RunReport, ThreadedScheduler};
use crate::gfx::{acquire, ACQUIRE_FAILURE_LIMIT};
use vitaslop_platform::gpu::depth_format;
use vitaslop_runtime::capture::Scene;
use vitaslop_runtime::ingest::pipeline::decrypt_container;
use vitaslop_runtime::ingest::vfs::MemVfs;
use vitaslop_runtime::link::link;
use vitaslop_runtime::{CtrlFrame, TouchFrame, VitaEnv, World};
use vitaslop_loader as loader;

use pollster::block_on;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::input::Input;
use crate::session::Session;

/// The Vita display resolution the guest draws in (pixel-space 2D coords are in this
/// space); the window opens here and the general renderer projects against it. The
/// front touch panel is twice this in each axis.
pub(crate) const GAME_W: u32 = 960;
pub(crate) const GAME_H: u32 = 544;
pub(crate) const PANEL_SCALE: f32 = 2.0;

/// Background clear color, matching the software oracle and the browser.
const CLEAR: [u8; 4] = [16, 16, 24, 255];


/// Scheduler quantum + per-frame round cap. The quantum matches the retail boot probe
/// (a fuel slice large enough that most between-host-call work finishes in one slice);
/// the per-frame round cap is generous - the first frame runs the whole boot.
const QUANTUM_FUEL: u64 = vitaslop_runtime::host::QUANTUM_FUEL;
const PER_FRAME_ROUNDS: u64 = 60_000_000;

/// The live input the window writes and the guest's world reads: the merged controller
/// frame plus the current mouse-as-touch (front panel, and the rear one when the opt-in rear-touch
/// setting is on). Shared behind a mutex because
/// `World` is `Send` (single-threaded here, so it never contends).
#[derive(Clone, Copy, Default)]
pub struct DesktopInput {
    pub ctrl: CtrlFrame,
    pub touch: Option<TouchFrame>,
    pub back_touch: Option<TouchFrame>,
}

pub type SharedInput = Arc<Mutex<DesktopInput>>;

/// The world the retail guest polls: a virtual 60 Hz clock, a seeded PRNG, and input
/// drawn from the shared [`DesktopInput`] cell the window updates each frame - unless a
/// playbook (or tape) run owns the pad. The native twin of the browser's `BrowserWorld`.
struct DesktopWorld {
    input: SharedInput,
    monotonic_us: u64,
    wall_us: u64,
    rng: u64,
}

impl DesktopWorld {
    fn new(input: SharedInput) -> Self {
        DesktopWorld {
            input,
            monotonic_us: 0,
            wall_us: 1_500_000_000_000_000,
            rng: 0x9E37_79B9_7F4A_7C15,
        }
    }
}

impl World for DesktopWorld {
    fn monotonic_us(&mut self) -> u64 {
        self.monotonic_us
    }
    fn wall_us(&mut self) -> u64 {
        self.wall_us
    }
    fn poll_ctrl(&mut self, port: u32) -> CtrlFrame {
        // A playbook (or tape) run owns the pad outright.
        if let Some((ctrl, _)) = vitaslop_playbook::engine::input(port) {
            return ctrl;
        }
        self.input.lock().unwrap().ctrl
    }
    fn poll_touch(&mut self, port: u32) -> TouchFrame {
        if port > 1 {
            return TouchFrame::default();
        }
        if let Some((_, touch)) = vitaslop_playbook::engine::input(port) {
            return touch;
        }
        // The rear panel's live input is the opt-in rear-touch setting's right button.
        let input = self.input.lock().unwrap();
        if port == 1 { input.back_touch } else { input.touch }.unwrap_or_default()
    }
    fn fill_random(&mut self, buf: &mut [u8]) {
        // SplitMix64, matching the runtime worlds, so a scripted run is reproducible.
        for chunk in buf.chunks_mut(8) {
            self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            for (i, b) in chunk.iter_mut().enumerate() {
                *b = (z >> (i * 8)) as u8;
            }
        }
    }
    fn set_frame(&mut self, frame: u64) {
        self.monotonic_us = frame.wrapping_mul(16_666);
        self.wall_us = 1_500_000_000_000_000u64.wrapping_add(self.monotonic_us);
    }
    fn poll_text(&mut self) -> Vec<vitaslop_runtime::world::TextKey> {
        std::mem::take(&mut *TEXT.lock().unwrap())
    }
}

/// Keys typed for the game's on-screen keyboard, waiting for its next `sceImeUpdate` - the
/// window pushes them ([`push_text`]), the guest's world drains them.
static TEXT: Mutex<Vec<vitaslop_runtime::world::TextKey>> = Mutex::new(Vec::new());

/// The most keys held for a keyboard nobody is reading; the oldest are dropped past it.
const TEXT_QUEUE_MAX: usize = 256;

/// One key typed on the window's keyboard, for the game's on-screen keyboard.
pub fn push_text(key: vitaslop_runtime::world::TextKey) {
    let mut q = TEXT.lock().unwrap();
    if q.len() >= TEXT_QUEUE_MAX {
        q.remove(0);
    }
    q.push(key);
}

/// Recursively collect every file under `root` as `(forward-slash relative path, bytes)`
/// - the shape `decrypt_container` expects for the extracted app directory.
fn read_dir_files(root: &Path) -> Result<Vec<(String, Vec<u8>)>, String> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir).map_err(|e| format!("read {}: {e}", dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("dir entry: {e}"))?;
            let path = entry.path();
            let ty = entry.file_type().map_err(|e| format!("file type: {e}"))?;
            if ty.is_dir() {
                // Not the game's - see `diskvfs::walk`.
                if dir.as_path() == root && entry.file_name() == vitaslop_native::compile_cache::DIR {
                    continue;
                }
                stack.push(path);
            } else {
                let rel = path
                    .strip_prefix(root)
                    .map_err(|e| format!("strip prefix: {e}"))?
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy())
                    .collect::<Vec<_>>()
                    .join("/");
                let bytes = std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
                out.push((rel, bytes));
            }
        }
    }
    Ok(out)
}

/// A rePatch overlay a run lays over its title: its record and its files on disk.
struct Overlay {
    dir: PathBuf,
    disk: crate::diskvfs::DiskVfs,
    meta: vitaslop_frontend::meta::RepatchMeta,
}

impl Overlay {
    fn open(dir: &Path) -> Result<Overlay, String> {
        let record = dir.join(vitaslop_runtime::ingest::repatch::RECORD);
        let text = std::fs::read_to_string(&record).map_err(|e| format!("rePatch {}: {e}", record.display()))?;
        let meta = serde_json::from_str(&text).map_err(|e| format!("rePatch {}: {e}", record.display()))?;
        Ok(Overlay { dir: dir.to_path_buf(), disk: crate::diskvfs::DiskVfs::open(dir)?, meta })
    }
}

/// The retail guest, stepped live on the preemptive scheduler. Owns the scheduler and
/// tracks the newest presented frame and whether the run has ended.
pub struct RetailGuest {
    sched: ThreadedScheduler<VitaEnv>,
    /// Every host function the title imports - see [`RetailGuest::install_apps`].
    import_nids: Vec<u32>,
    /// Every scene of the newest presented frame, in submission order.
    scenes: Vec<Scene>,
    /// The display buffers the guest FLIPPED while those scenes were captured - see
    /// [`vitaslop_platform::gpu::gxm::GxmRenderer::set_presented`].
    presents: Vec<u32>,
    finished: bool,
    err: Option<String>,
    /// The report that ENDED the run, when one did.
    ///
    /// Without this a run that stops early prints only the frame it reached, and every
    /// terminal outcome looks identical to "the target was reached": a deadlock, a thread
    /// exiting, a round budget running out and a clean finish all produce the same line.
    /// MEASURED cost of not having it: a retail headless run that stops at frame 1 was
    /// read as a clock pathology and worked around three times before anyone asked what
    /// actually ended it.
    ended_by: Option<String>,
    /// The guest's own saved state on disk, when the caller asked for it with
    /// [`persist_to`](RetailGuest::persist_to). `None` means this run does not persist -
    /// which is the default, because a measurement run must not silently start from a
    /// different saved state than the run it is compared against.
    save: Option<vitaslop_native::SaveStore>,
    /// Decrypt + link + transpile + instantiate time, measured once at construction.
    pub build_ms: f64,
    /// The GAME time the last [`RetailGuest::advance`] frame took - what a live window paces
    /// its next frame by (see `Session::tick`).
    last_advance_us: u64,
}

impl RetailGuest {
    /// Load, decrypt, link, transpile, and instantiate the title in `dir` for live
    /// execution over the shared `input` cell (or a playbook run, which owns the pad).
    ///
    /// `main_exec`: the app's executable (an `sceAppMgrLoadExec` path) in
    /// the main executable's place - the process a title's `LoadExec` asked for. See
    /// [`Self::take_exec_request`].
    ///
    /// `repatch`: a rePatch overlay directory to lay over the title (see
    /// `vitaslop_runtime::ingest::repatch` and `library::active_repatch`), or `None`.
    pub fn new_with_exec(
        dir: &Path,
        input: SharedInput,
        main_exec: Option<&str>,
        repatch: Option<&Path>,
    ) -> Result<RetailGuest, String> {
        let t0 = Instant::now();
        let overlay = repatch.map(Overlay::open).transpose()?;
        // >>> THE DATA FILES STAY ON DISK. See `crate::diskvfs`.
        //
        // A decrypted-dump tree - which is what every extracted title here is - mounts LAZILY:
        // the manifest and the loadable modules are read (link and transpile want the whole
        // image, and they are a few megabytes), and the data files are served a read at a time
        // from handles opened once. Reading them all instead held 2,822 MB at frame 0 on one
        // title and peaked at 4,940 MB during the load, for bytes the title had not asked for.
        // The browser has mounted this way since it had to; the desktop merely could afford not
        // to, and paid for it on every measurement run.
        //
        // Anything that is NOT a dump (a picked .pkg, a PFS tree) still goes through the eager
        // container decrypt below - that path has to hold its output anyway, and it is not what
        // a measurement or a play session uses.
        //
        // `VITASLOP_EAGER_FILES=1` is the arm back, and it exists so the change can be A/B'd
        // bit-for-bit from ONE build: a lazy read serves the same bytes or it does not, and a
        // picture is the only thing that says so.
        let disk = crate::diskvfs::DiskVfs::open(dir)?;
        let eager = std::env::var_os("VITASLOP_EAGER_FILES").is_some();
        let lazy = (!eager)
            .then(|| vitaslop_runtime::ingest::pipeline::dump_root(&disk))
            .flatten()
            .map(|root| vitaslop_runtime::ingest::pipeline::mount_dump_lazy(&disk, &root))
            .transpose()
            .map_err(|e| format!("mount dump: {e:?}"))?;
        let (mut game_modules, mut execs, mut resident, backing) = match lazy {
            Some(dump) => {
                let backing =
                    crate::diskvfs::DiskBacking::new(disk.under(&dump.files_prefix));
                println!(
                    "loaded: {} data file(s), {:.0} MB, served FROM DISK (not resident)",
                    backing.file_count(),
                    backing.total_bytes() as f64 / 1e6,
                );
                (dump.modules, dump.execs, None, Some(backing))
            }
            None => {
                let files = read_dir_files(dir)?;
                let mut vfs = MemVfs::new();
                for (path, bytes) in files {
                    vfs.insert(path, bytes);
                }
                let game = decrypt_container(&mut vfs).map_err(|e| format!("decrypt: {e:?}"))?;
                (game.modules, game.execs, Some(game.files), None)
            }
        };
        if let Some(o) = &overlay {
            let code = vitaslop_runtime::ingest::repatch::read_code(&o.meta.code, |p| {
                std::fs::read(o.dir.join(p)).map_err(|e| format!("rePatch {p}: {e}"))
            })?;
            for m in &code {
                println!("rePatch: {} replaces the title's ({} KB)", m.path, m.elf.len() / 1024);
            }
            vitaslop_runtime::ingest::repatch::apply_code(&mut game_modules, &mut execs, code);
        }
        if let Some(path) = main_exec {
            let rel = vitaslop_runtime::ingest::pipeline::exec_rel_path(path);
            let exec = execs
                .into_iter()
                .find(|m| m.path == rel)
                .ok_or_else(|| format!("sceAppMgrLoadExec(\"{path}\"): the app carries no executable at {rel}"))?;
            println!("exec: {path} replaces the main executable ({} KB)", exec.elf.len() / 1024);
            match game_modules.iter().position(|m| m.path == "eboot.bin") {
                Some(slot) => game_modules[slot] = exec,
                None => game_modules.push(exec),
            }
        }
        let modules = game_modules
            .iter()
            .map(|m| loader::load(&m.elf))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("load module: {e:?}"))?;
        // The module images are only needed by `load` above; the linked program owns what it
        // took from them. Dropped here rather than at the end of the function because link and
        // transpile are the allocation peak of the whole system.
        drop(game_modules);
        // This run stands up the THREADED scheduler, so the host mirror block exists and is
    // refreshed at its resume point - which is what lets the RTC tick be read inline.
    // See `vitaslop_runtime::vita::set_preemptive_linking`.
    vitaslop_runtime::vita::set_preemptive_linking(true);
    // And whether its guest threads will run AT ONCE (`VITASLOP_SMP`, which the shell's
    // settings set as the browser's do): that refuses the inline forms that assume one thread
    // runs at a time. See `vita::set_smp_linking` and `vitaslop_native::smp`.
    let smp = vitaslop_native::smp::enabled();
    vitaslop_runtime::vita::set_smp_linking(smp);
    let linked = link(modules);
    // Reset at once: the flag is process-wide and read only by `link`, so left set it would
    // make a later link in this process (a test, a second title) inline a clock read its
    // scheduler does not refresh.
    vitaslop_runtime::vita::set_preemptive_linking(false);
    vitaslop_runtime::vita::set_smp_linking(false);
    let linked = linked.map_err(|e| format!("link: {e:?}"))?;

        let world: Box<dyn World + Send> = Box::new(DesktopWorld::new(input));
        let import_nids: Vec<u32> = linked.imports.iter().map(|&(_, nid)| nid).collect();
        let mut env = VitaEnv::new(linked.imports.clone(), linked.base, linked.mem_bytes, world);
        // Movie playback decodes on this machine's own H.264 decoder. Installing the port
        // here rather than inside the engine is what keeps the engine free of a decoder:
        // the browser build installs the WebCodecs-backed one through the same seam.
        env.state.video = Box::new(vitaslop_platform::video::H264Factory);
        env.state.audio_dec = Box::new(vitaslop_platform::audio_dec::AacFactory);
        env.state.set_alloc_base(linked.alloc_base);
        env.state.set_process_param(linked.process_param);
        env.state.set_main_thread_request(linked.main_thread_request());
        env.state.set_modules(linked.loaded_modules.clone());
        env.state.set_unhandled_imports(linked.unhandled_imports.clone());
        env.state.set_tls_template(linked.tls_template);
        env.state.set_preemptive(true);
        // A rePatch overlay goes in FIRST: the first backing to serve a path keeps it, which is
        // the plugin's rule - an overlay file replaces the title's, anything else falls through.
        let mut overlaid = std::collections::HashSet::new();
        if let Some(o) = &overlay {
            let files = o.disk.under(vitaslop_runtime::ingest::repatch::APP_DIR);
            overlaid.extend(files.iter().map(|(p, _)| vitaslop_runtime::host::vfs_key(p)));
            let b = crate::diskvfs::DiskBacking::new(files);
            println!("rePatch: {} file(s), {:.1} MB laid over the title", b.file_count(), b.total_bytes() as f64 / 1e6);
            env.state.set_file_backing(Box::new(b));
        }
        // Either the disk serves the assets on demand, or - for a container that had to be
        // decrypted whole - they are MOVED (not cloned) into the guest filesystem.
        match (backing, resident.take()) {
            (Some(b), _) => env.state.set_file_backing(Box::new(b)),
            (None, Some(files)) => {
                // A resident file would win over every backing, the overlay's included.
                for (path, bytes) in files.into_files() {
                    if !overlaid.contains(&vitaslop_runtime::host::vfs_key(&path)) {
                        env.state.add_file(&path, bytes);
                    }
                }
            }
            (None, None) => {}
        }
        env.state.mount_own_folder(&import_nids);
        // Its add-on directories, ahead of the add-ons themselves (`mount_addons`, later). One the
        // player has not installed is present all the same, as the plugin reports it.
        if let Some(o) = &overlay {
            for name in &o.meta.addcont {
                let files = o.disk.under(&format!("{}{name}/", vitaslop_runtime::ingest::repatch::ADDCONT_DIR));
                println!("rePatch: {} file(s) laid over add-on {name}", files.len());
                env.state.add_addcont(name, Box::new(crate::diskvfs::DiskBacking::new(files)));
            }
        }

        // >>> THE BOOT'S OWN RESIDENCY, BRACKETED. See `vitaslop_platform::heap`.
        //
        // Transpile is the allocation peak of the whole system and nothing said where in the
        // boot it was paid. These two lines bracket it: whatever the peak rises to between them
        // is the transpiler's, and the LIVE figure after it is what the run then carries. The
        // browser's ceiling is 4,096 MB and its transpile happens in a worker of its own, so the
        // peak here is the number that decides whether a title can be brought up at all.
        {
            let (live, peak) = vitaslop_platform::heap::live_peak_mb();
            println!("loaded: RUST HEAP before transpile - live {live} MB, peak {peak} MB");
        }
        vitaslop_platform::heap::reset_peak();
        // `VITASLOP_HEAP_TRACE=<min MB>` (or `<min KB>K`): keep a backtrace for every live
        // allocation of at least that size, and name the holders on every heap line - see
        // `heap::trace_large`. KB because 1 MB named only 133 of a football title's 421 MB live in play.
        if let Some(bytes) = std::env::var("VITASLOP_HEAP_TRACE").ok().and_then(|v| {
            let v = v.trim();
            match v.strip_suffix(['K', 'k']) {
                Some(kb) => kb.parse::<usize>().ok().map(|kb| kb * 1024),
                None => v.parse::<usize>().ok().map(|mb| mb * 1024 * 1024),
            }
        }) {
            vitaslop_platform::heap::trace_large(bytes);
            println!("loaded: heap ledger armed - every live allocation of {} KB or more keeps its backtrace", bytes / 1024);
        }
        // The compiled module is kept beside the game (see `vitaslop_native::compile_cache`), so
        // only the first boot after a build pays the transpile and the Cranelift compile.
        // `VITASLOP_COMPILE_CACHE=0` bypasses it (neither read nor written).
        let cache = (std::env::var("VITASLOP_COMPILE_CACHE").as_deref() != Ok("0"))
            .then(|| {
                let exec = main_exec.unwrap_or("eboot.bin");
                let exec = match overlay.as_ref().map(|o| o.meta.code_hash.as_str()) {
                    Some(h) if !h.is_empty() => format!("{exec}+rp{h}"),
                    _ => exec.to_string(),
                };
                vitaslop_native::compile_cache::CompileCache::new(dir, &exec)
            });
        let (sched, _stubs) = if smp {
            println!(
                "loaded: PARALLEL guest threads on {} worker(s) (VITASLOP_SMP) - not deterministic",
                vitaslop_native::smp::worker_count()
            );
            ThreadedScheduler::from_linked_smp(&linked, env, QUANTUM_FUEL, cache.as_ref())
        } else {
            ThreadedScheduler::from_linked_with_cache(&linked, env, QUANTUM_FUEL, cache.as_ref())
        }
        .map_err(|e| format!("scheduler: {e:?}"))?;
        {
            let (live, peak) = vitaslop_platform::heap::live_peak_mb();
            println!("loaded: RUST HEAP after transpile+instantiate - live {live} MB, TRANSPILE PEAK {peak} MB");
        }
        // >>> NO DETERMINISM SIGNATURE unless something will read it. The fold hashes every
        // retired scene's vertices, indices and uniforms - 3.5 MB a frame on a race, MEASURED
        // at 8.0% of a desktop frame - and this path never prints or compares one. The
        // BROWSER has been gated since 2026-08-19e; the desktop was not, so `--headless`
        // renders (the GPU oracle every render decision here is judged by) were paying it.
        // `VITASLOP_SIGNATURE=1` asks for one back, the same spelling both other engines use.
        sched
            .host()
            .state
            .capture
            .set_signature_wanted(vitaslop_runtime::knobs::flag("VITASLOP_SIGNATURE") || signature_every() != 0);
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(RetailGuest { sched, import_nids, scenes: Vec::new(), presents: Vec::new(), finished: false, err: None, ended_by: None, save: None, build_ms, last_advance_us: 0 })
    }

    /// Keep this title's saved state under `root`, and put back whatever a previous run
    /// left there.
    ///
    /// >>> CALL BEFORE THE FIRST [`advance`](RetailGuest::advance), and nothing here can
    /// > > > check that you did. Restoring replaces files the title may already hold open
    /// > > > descriptors on, so doing it mid-run corrupts exactly the state it is trying to keep.
    /// > > > Construction has just returned and the guest has not been stepped, which is why this
    /// > > > is a separate call taken immediately rather than a fourth argument to `new`.
    /// Install every add-on under `root`: each subdirectory holding a decrypted dump (what an
    /// add-on import writes - see `library::addons_dir`). Call before the first step, like
    /// [`persist_to`](Self::persist_to). An add-on that will not mount fails the run: playing
    /// on without content the player installed is a different game than the one they asked for.
    pub fn mount_addons(&mut self, root: &Path) -> Result<usize, String> {
        let Ok(rd) = std::fs::read_dir(root) else { return Ok(0) };
        let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        dirs.sort();
        let mut n = 0;
        for dir in dirs {
            // Turned off on the title page: kept, not installed. A folder with no record (one
            // handed to `--addons` by hand) is on.
            if let Ok(text) = std::fs::read_to_string(dir.join("addon.json"))
                && serde_json::from_str::<vitaslop_frontend::meta::AddonMeta>(&text).is_ok_and(|m| m.disabled)
            {
                println!("add-on: {} is turned off, skipped", dir.display());
                continue;
            }
            let disk = crate::diskvfs::DiskVfs::open(&dir)?;
            // The manifest is written last, so a folder without one is an import that did not
            // finish - not an add-on yet.
            let Some(droot) = vitaslop_runtime::ingest::pipeline::dump_root(&disk) else {
                println!("add-on: {} holds no finished import, skipped", dir.display());
                continue;
            };
            let dump = vitaslop_runtime::ingest::pipeline::mount_dump_lazy(&disk, &droot)
                .map_err(|e| format!("add-on {}: {e:?}", dir.display()))?;
            let name = vitaslop_runtime::ingest::addcont::dir_name(&dump.content_id)
                .ok_or_else(|| format!("add-on {}: content id {:?} names no add-on directory", dir.display(), dump.content_id))?
                .to_string();
            let backing = crate::diskvfs::DiskBacking::new(disk.under(&dump.files_prefix));
            println!("add-on: {name} ({} file(s), {:.1} MB)", backing.file_count(), backing.total_bytes() as f64 / 1e6);
            self.sched.host().state.add_addcont(&name, Box::new(backing));
            n += 1;
        }
        Ok(n)
    }

    pub fn persist_to(&mut self, root: &Path, game_dir: &Path) -> Result<(), String> {
        // Asked of the container, not of the path - see `SaveStore::title_for`.
        let sfo = self.sched.host().state.read_file("app0:/sce_sys/param.sfo");
        let (title, from_container) =
            vitaslop_native::SaveStore::title_for(&game_dir.to_string_lossy(), sfo.as_deref());
        if !from_container {
            println!(
                "[gamedata] this container names no title id; saves are filed under {title:?} (its directory name), which another title extracted the same way would share"
            );
        }
        let mut store = vitaslop_native::SaveStore::new(root, &title);
        match store.restore(&mut self.sched.host().state) {
            // Status, not stdout: this is the run describing itself, and the shell shows it
            // in its diagnostics view rather than at whoever is playing.
            Ok(Some(report)) => tracing::info!(
                target: "vitaslop::status",
                "[gamedata] restored from {}: {report}", store.path().display()
            ),
            Ok(None) => tracing::info!(
                target: "vitaslop::status",
                "[gamedata] no saved state at {} yet", store.path().display()
            ),
            // A container that exists and does not parse fails the run. Starting fresh over
            // the top of it is how a save gets silently played past and then overwritten.
            Err(e) => return Err(format!("game data: {e}")),
        }
        self.save = Some(store);
        Ok(())
    }

    /// Write the guest's saved state out if it has changed. `force` skips the rate floor;
    /// take it at the end of a run, or the last few seconds of play are lost every time.
    ///
    /// A failure is REPORTED and the run continues: the state is still in memory and the
    /// next attempt three seconds later may well succeed, whereas ending a session over a
    /// transient write error throws away the very thing being saved. It repeats until it
    /// works or the run ends, so it cannot go unnoticed.
    pub fn flush_save(&mut self, force: bool) {
        let Some(store) = self.save.as_mut() else { return };
        match store.flush(&mut self.sched.host().state, force) {
            Ok(Some(n)) => println!("[gamedata] wrote {n} bytes to {}", store.path().display()),
            Ok(None) => {}
            Err(e) => eprintln!("[gamedata] WRITING {} FAILED: {e}", store.path().display()),
        }
    }

    /// Step the guest one display frame. Keeps the newest captured scene and drops the
    /// rest (render-to-texture intermediates); marks the run finished on end/trap.
    pub fn advance(&mut self) {
        if self.finished {
            return;
        }
        let before = self.sched.frames();
        let clock_before = self.sched.host().state.now_us();
        let report = self.sched.run_frames(before + 1, PER_FRAME_ROUNDS);
        // Usually one; more after a slow present the guest ran on through
        // (`vitaslop_native::smp::late_present`), all taken now and the newest shown.
        let taken = self.sched.frames().saturating_sub(before).max(1);
        // An OVERLAPPED parallel run: the guest ran this frame during the last present and runs
        // the next one now, so the clock around this call is not this frame's - its own flips
        // are. The browser's rule (`frame_advance_us`).
        self.last_advance_us = match self.sched.frame_span_us(before, before + taken) {
            Some(us) if self.sched.overlapped() => us,
            _ => self.sched.host().state.now_us().saturating_sub(clock_before),
        };
        {
            let mut host = self.sched.host();
            let cap = &mut host.state.capture;
            // Diagnostic (VITASLOP_DUMP_SCENES): a frame can contain several GXM scenes
            // (render-to-texture passes plus the display pass). Only the last is kept, so
            // knowing how many there were - and how big each is - is the difference between
            // "the geometry is missing" and "the geometry is in a pass we discard".
            if std::env::var_os("VITASLOP_DUMP_SCENES").is_some() && !cap.scenes.is_empty() {
                let shape: Vec<String> = cap
                    .scenes
                    .iter()
                    .map(|s| match &s.color {
                        Some(c) => format!("{}draws@{}x{}", s.draws.len(), c.width, c.height),
                        None => format!("{}draws@no-surface", s.draws.len()),
                    })
                    .collect();
                eprintln!("SCENES frame={}: [{}]", self.sched.frames(), shape.join(", "));
            }
            // Keep the WHOLE frame, not just its last scene. A 3D title renders its world
            // (and shadow maps, reflections, post chains) into offscreen surfaces and then
            // composites them; keeping only the last scene keeps only the composite, and
            // the world never gets drawn at all - a retail racer's race was a live HUD over
            // black for exactly this reason. An empty list means the guest submitted no
            // scene this frame, in which case the previous frame's stays on screen.
            // >>> A SCENE WHOSE GEOMETRY IS STILL PENDING IS NOT TAKEN. Its vertex bytes are
            // read at the guest's GPU wait or flip (`resolve_deferred_geometry`), and on a
            // title whose frame boundary (a vblank wait) comes BETWEEN `sceGxmEndScene` and
            // that flip, taking it here hands the renderer a scene with NO vertices and the
            // flip finds nothing to read into. MEASURED on a football title's intro: every
            // draw of every frame "carried no vertices", scenes_held=0 at each resolve. Such a
            // scene stays in the capture and is taken at the next boundary, after its flip.
            // >>> OVERLAPPED (`vitaslop_native::smp::overlap`), the guest is already building the
            // NEXT frame while this one is taken: only the scenes before this frame's flip are
            // its own. `take_scenes_through_flip` leaves the pending ones exactly as the
            // partition below does.
            // THROUGH the capture, never a raw `mem::take`: `take_frame_scenes` keeps the pending
            // scenes exactly as a partition would AND folds the taken ones into the determinism
            // signature. The raw take walked every scene past the fold, so a desktop headless
            // signature (and its `sigtrace`) covered the egress ledger alone - `scenes=0` at every
            // frame, the same hash at f500 and f1000 of a run that was rendering.
            // The running signature (and the one-frame digest) BEFORE the take, while this frame's
            // scenes are still in the capture to describe - the browser prints at the same point.
            trace_signature(cap, self.sched.frames());
            let overlapped = self.sched.overlapped();
            let ready = if overlapped {
                cap.take_scenes_through_flips(taken as usize)
            } else {
                cap.take_frame_scenes()
            };
            if !ready.is_empty() {
                self.scenes = ready;
                // Kept with the scenes they belong to, and for the same reason: these are the
                // buffers the guest FLIPPED while those scenes were captured, which is what
                // lets the renderer recognise a frame that straddles a flip instead of
                // classifying half of it as an offscreen pass. See
                // `GxmRenderer::set_presented`.
                self.presents = cap.presents.clone();
            }
            cap.trace.clear();
            cap.trace_thid.clear();
            cap.presents.clear();
        }
        match report {
            RunReport::FramesReached(_) => {}
            RunReport::Error(e) => {
                self.finished = true;
                self.err = Some(e);
            }
            other => {
                self.finished = true;
                self.ended_by = Some(format!("{other:?}"));
            }
        }
        // The frame that ENDS the run is the one whose save would otherwise be lost, so it
        // is written past the rate floor. Every other frame pays one bool.
        let ending = self.finished;
        self.flush_save(ending);
    }

    /// The guest's OWN diagnostic output: everything it has written to fd 1/2 this run.
    ///
    /// Retail titles ship a lot of their own logging, and it is the developer's account of
    /// what the game thinks is happening - which beats reverse-engineering the answer, and
    /// has already identified a hang on another title in one line. The engine has been
    /// capturing this all along with nothing in the headless path to read it.
    /// The guest's virtual clock, in microseconds.
    ///
    /// Worth reporting next to the frame count: a title that paces its simulation off the
    /// wall clock but caps how far it will step per frame goes WRONG QUIETLY when this
    /// runs fast - the race timer counts up several times too quickly while the car
    /// crawls, and neither symptom names the clock. One frame is 1/60 s, so the ratio of
    /// this to `frames / 60` should be 1.
    pub fn clock_us(&mut self) -> u64 {
        self.sched.host().state.now_us()
    }

    /// `(from quanta, from the frame top-up, from idle jumps)` microseconds of game clock.
    /// Printed next to the clock so a cross-engine comparison can see WHICH source
    /// differs, not merely that the totals do.
    pub fn clock_sources(&mut self) -> (u64, u64, u64) {
        self.sched.host().state.clock_sources()
    }

    /// The game time the last advanced frame took, in microseconds.
    pub fn last_advance_us(&self) -> u64 {
        self.last_advance_us
    }

    /// Game time the clock's WALL FLOOR has added so far (`VitaState::clock_from_wall_us`) - the
    /// pull a slow guest gets toward real time, which a pacer must not charge as game time.
    pub fn clock_from_wall_us(&mut self) -> u64 {
        self.sched.host().state.clock_from_wall_us()
    }

    /// The presenter's mark for a present, so the parallel guest runs on through a slow one -
    /// see `vitaslop_native::smp::late_present`. `None` on the one-at-a-time engine.
    pub fn late_handle(&self) -> Option<vitaslop_native::smp::LatePresent> {
        self.sched.late_handle()
    }

    /// Frames the guest ran during slow presents, for the exit report.
    pub fn late_opened(&self) -> u64 {
        self.sched.late_opened()
    }

    /// Stop the guest for a write into memory it may also be writing - see
    /// `ThreadedScheduler::pause_guest`. Nothing on the one-at-a-time engine.
    pub fn pause_guest(&mut self) {
        self.sched.pause_guest();
    }

    pub fn resume_guest(&mut self) {
        self.sched.resume_guest();
    }

    /// The parallel engine's per-worker line (`VITASLOP_SMP`), `None` on the one-at-a-time one.
    pub fn smp_report(&self) -> Option<String> {
        self.sched.smp_report()
    }

    /// Where the guest's `sceAudioOut` grains go. Left alone they go nowhere (`NullSink`),
    /// which is what every headless and measurement run wants; the window installs
    /// [`crate::audio_out::NativeAudioSink`] over the speakers.
    pub fn set_audio_sink(&mut self, sink: Box<dyn vitaslop_runtime::AudioSink + Send>) {
        self.sched.host().state.audio = sink;
    }

    /// Seconds of sound the guest has submitted through `sceAudioOutOutput`.
    pub fn audio_produced_seconds(&mut self) -> f64 {
        self.sched.host().state.audio_produced_seconds()
    }

    /// Every LIVE thread that is parked at the end of the run, with the wait it is parked in.
    ///
    /// The counterpart of [`idle_attribution`](Self::idle_attribution), which accounts only for
    /// waits that BOUGHT clock: a thread parked on something untimed buys none, so it is absent
    /// there and present here. Printed beside it so a desktop run and a browser run - whose
    /// panel prints the same list from the same runtime function - can be diffed thread for
    /// thread, which is how a browser-ONLY stall gets named.
    pub fn blocked_threads(&mut self) -> String {
        let v = self.sched.host().state.blocked_threads();
        if v.is_empty() {
            return String::new();
        }
        let mut s = format!("headless: {} thread(s) parked at the end of the run:
", v.len());
        for (thid, name, state) in &v {
            s.push_str(&format!("  thid {thid:#x} {name:?}: {state}
"));
        }
        s
    }

    /// Where the IDLE part of the game clock went, largest owner first. See
    /// `VitaState::idle_attribution` for why a total is not enough.
    pub fn idle_attribution(&mut self) -> String {
        let v = self.sched.host().state.idle_attribution();
        Self::format_idle_attribution("headless: the idle clock", &v)
    }

    /// The idle attribution as data, for a WINDOW: a caller snapshots it at one frame and
    /// hands the snapshot to [`Self::idle_attribution_since`] at another.
    pub fn idle_attribution_raw(&mut self) -> Vec<(vitaslop_runtime::host::IdleOwner, u64, u64)> {
        self.sched.host().state.idle_attribution()
    }

    /// Where the idle clock went SINCE `before` - the windowed reading.
    ///
    /// # Why the cumulative one is not enough
    /// The end-of-run figure counts from boot, and a title's boot and front end are a
    /// different program from its gameplay: MEASURED on a retail racer, one thread's
    /// 1.95 million 28-us sleeps read as "the race parks ~200 times a frame" for a
    /// session, and the windowed figure is what says whether any of them are in the
    /// race at all. Same reason `VITASLOP_CALLSITES_WINDOW` exists for the call tally.
    pub fn idle_attribution_since(
        &mut self,
        before: &[(vitaslop_runtime::host::IdleOwner, u64, u64)],
    ) -> String {
        let now = self.idle_attribution_raw();
        let mut delta: Vec<(vitaslop_runtime::host::IdleOwner, u64, u64)> = now
            .into_iter()
            .map(|(owner, us, jumps)| {
                let (us0, j0) = before
                    .iter()
                    .find(|(o, _, _)| *o == owner)
                    .map(|&(_, u, j)| (u, j))
                    .unwrap_or((0, 0));
                (owner, us.saturating_sub(us0), jumps.saturating_sub(j0))
            })
            .filter(|(_, _, jumps)| *jumps > 0)
            .collect();
        delta.sort_by_key(|d| std::cmp::Reverse(d.1));
        Self::format_idle_attribution("callsites: the window's idle clock", &delta)
    }

    fn format_idle_attribution(
        head: &str,
        v: &[(vitaslop_runtime::host::IdleOwner, u64, u64)],
    ) -> String {
        if v.is_empty() {
            return String::new();
        }
        let total: u64 = v.iter().map(|(_, us, _)| us).sum();
        let mut s = format!("{head} ({:.1}s) was bought by:\n", total as f64 / 1e6);
        for (owner, us, jumps) in v.iter().take(8) {
            s.push_str(&format!(
                "  {:>8.3}s over {jumps:>8} jump(s), mean {:>7.1}us - {} on thread {:#x}\n",
                *us as f64 / 1e6,
                *us as f64 / jumps.max(&1).to_owned() as f64,
                owner.kind.name(),
                owner.thid,
            ));
        }
        s
    }

    /// Who got the CPU, and how much of the device's parallelism the run used. The two
    /// belong together: a lopsided share is only a problem if the starved threads were
    /// READY, and the second report is what says so.
    /// Overwrite guest memory - the path a RENDER TARGET's pixels take back to the guest.
    ///
    /// A title that reads texels out of a target it drew (this one's ambient probe is a 128x128
    /// grid it indexes on the CPU) reads its allocator's poison unless the rendered pixels are
    /// put back. See `vitaslop_native::apply_rtt_writebacks`.
    /// Install the `sceGxmEndScene` completion hook - see `VitaState::complete_scene_now`.
    pub fn install_complete_scene_hook(
        &self,
        hook: Box<dyn FnMut(&[Scene]) -> Vec<(u32, u32, u32, Vec<u8>)> + Send>,
    ) {
        self.sched.host().state.complete_scene_now = Some(hook);
    }

    pub fn write_guest(&self, addr: u32, bytes: &[u8]) {
        self.sched.write_guest(addr, bytes);
    }

    /// Read guest memory - the writeback's own gate reads a target's bytes to decide whether
    /// anything has ever been written there.
    pub fn read_guest(&self, addr: u32, len: usize) -> Vec<u8> {
        self.sched.read_guest(addr, len)
    }

    /// The `top` host calls by total time since the profiler was last reset, one line each -
    /// `VITASLOP_PERF` only (the bench binary's table, for the window).
    pub fn host_call_report(&mut self, top: usize, frames: f64) -> Vec<String> {
        let s = vitaslop_native::perf::snapshot();
        let host = self.sched.host();
        let mut out = vec![format!(
            "host calls: {} ({:.0} per frame), {:.2} ms per frame in the import closure, of which {:.2} ms in handlers",
            s.calls,
            s.calls as f64 / frames,
            s.import_ns as f64 / 1e6 / frames,
            s.dispatch_ns as f64 / 1e6 / frames
        )];
        for c in s.by_selector.iter().take(top) {
            let name = match host.import_at(c.selector) {
                Some((_, func_nid)) => match vitaslop_runtime::nid::name(func_nid) {
                    "" | "?" => format!("{func_nid:#010x}"),
                    n => n.to_string(),
                },
                None => format!("selector {}", c.selector),
            };
            out.push(format!(
                "  {name:<40} {:>8.1} calls/frame {:>7.3} ms/frame {:>8.2} us/call",
                c.calls as f64 / frames,
                c.ns as f64 / 1e6 / frames,
                c.ns as f64 / 1e3 / c.calls.max(1) as f64
            ));
        }
        out
    }

    /// Whether the game has its on-screen keyboard (SceIme) open, so typing goes to it.
    pub fn ime_open(&mut self) -> bool {
        self.sched.host().state.ime.is_open()
    }

    pub fn scheduler_report(&self) -> String {
        format!("{}{}", self.sched.cpu_share_report(), self.sched.runnable_report())
    }

    /// What this run translated at run time, for the end-of-run report.
    pub fn runtime_stats(&self) -> vitaslop_native::RuntimeStats {
        self.sched.runtime_stats()
    }

    /// One line per guest memory space (`sceClibMspace*`): how full it is and whether the
    /// title is DRAINING it. See `vitaslop_runtime::mspace::Mspace`.
    pub fn mspace_report(&mut self) -> Vec<String> {
        self.sched.host().state.mspace_report()
    }

    pub fn guest_stdout(&mut self) -> Vec<u8> {
        self.sched.host().state.capture.stdout.clone()
    }

    /// The size of the buffer the guest last handed `sceDisplaySetFrameBuf`, which is what a
    /// frame must be RENDERED at. It is not always the panel: a title may render its front
    /// end smaller and let the display controller stretch it, and composing such a frame at
    /// the panel size puts the picture in a corner. See `VitaState::display_size`.
    pub fn display_size(&mut self) -> (u32, u32) {
        self.sched.host().state.display_size()
    }

    /// The newest presented frame's scenes, in submission order; empty until the guest
    /// has flipped once.
    pub fn current(&self) -> &[Scene] {
        &self.scenes
    }
    /// The display buffers the guest flipped while [`Self::current`] was captured.
    pub fn current_presents(&self) -> &[u32] {
        &self.presents
    }
    pub fn finished(&self) -> bool {
        self.finished
    }

    /// Install `apps` for a guest that can start them (see `vita::shell`): each one's
    /// `sce_sys/` - its name, icon and pictures - appears under `ux0:app/<title id>/`, and a
    /// launch of it is accepted. The rest of an installed title is not mounted: it is what the
    /// title's own boot opens. Call before the first step, like [`mount_addons`](Self::mount_addons).
    pub fn install_apps(&mut self, apps: &[InstalledApp]) -> Result<usize, String> {
        let st = &mut self.sched.host().state;
        if !vitaslop_runtime::vita::shell::launches_apps(self.import_nids.iter().copied()) {
            return Ok(0);
        }
        for app in apps {
            let root = app.dir.join("files").join("sce_sys");
            let files = crate::diskvfs::DiskVfs::open(&root)
                .map_err(|e| format!("installed app {}: {e}", app.title_id))?
                .under("")
                .into_iter()
                .map(|(rel, p)| (format!("sce_sys/{rel}"), p))
                .collect();
            st.add_installed_app(&app.title_id, Box::new(crate::diskvfs::DiskBacking::new(files)));
        }
        println!("installed apps: {} shown to this title", apps.len());
        Ok(apps.len())
    }

    /// The application the guest asked the system to start, once the guest has ended
    /// (`VitaState::take_launch_request`).
    pub fn take_launch(&mut self) -> Option<vitaslop_runtime::vita::shell::LaunchRequest> {
        self.finished.then(|| self.sched.host().state.take_launch_request()).flatten()
    }

    /// Start this title with a launch's parameter (`VitaState::set_app_param`).
    pub fn set_app_param(&mut self, param: &str) {
        self.sched.host().state.set_app_param(param);
    }

    /// The executable the guest's `sceAppMgrLoadExec` asked to replace this process with, if
    /// that is how the run ended - taken, so a host acts on it once.
    pub fn take_exec_request(&mut self) -> Option<String> {
        if !self.finished {
            return None;
        }
        self.sched.host().state.exec_request.take()
    }
    pub fn frames(&self) -> u64 {
        self.sched.frames()
    }


    /// `(total fuel burned, samples, largest single burn)` - the accounting behind the
    /// game clock's CPU charge. See [`vitaslop_runtime::sched::SchedCore::fuel_report`].
    pub fn fuel_report(&self) -> (u64, u64, u64) {
        self.sched.fuel_report()
    }
    pub fn error(&self) -> Option<&str> {
        self.err.as_deref()
    }
    /// Why the run ended, when it ended before the frame target. See [`Self::ended_by`].
    pub fn ended_by(&self) -> Option<&str> {
        self.ended_by.as_deref()
    }

    /// Guest memory at `addr`, for `VITASLOP_PEEK`.
    pub fn peek(&self, addr: u32, len: usize) -> Vec<u8> {
        self.sched.read_guest(addr, len)
    }
}

/// `VITASLOP_PEEK=<hex addr>[/<dec off>]*:<len>[,...]`: hex-dump guest memory at the END of a
/// headless run, as words with their addresses.
///
/// The alternative is a store watchpoint, and the two answer different questions. A watchpoint
/// says WHO wrote a word; this says WHAT IS THERE, which is what you need when the suspicion is
/// about the neighbours - "is this a table of records, and does the one next door hold the value
/// this draw should have had". A watchpoint cannot show you a record nobody wrote.
///
/// # The `/off` hops, and why they are not a convenience
/// What is actually being looked for is almost never at a fixed address: it is at the end of a
/// POINTER CHAIN rooted in one. `0x816F07B8/0/4` reads the word at `0x816F07B8+0`, then the word
/// at `that+4`, and dumps from there. Without the hops each link costs its own headless replay -
/// the same run, three times, to walk two pointers - and the addresses in between are heap, so
/// they move and the runs cannot even be mixed.
///
/// Every hop is PRINTED, and a hop through a null or unmapped word STOPS and says so, because
/// the failure it replaces is silent: `read_guest` on a bad address returns zeros, so a broken
/// chain otherwise hex-dumps a screenful of `00000000` that reads exactly like a real region
/// nobody has written yet.
fn peek_regions(guest: &RetailGuest) {
    let Ok(spec) = std::env::var("VITASLOP_PEEK") else { return };
    for part in spec.split(',') {
        let Some((a, n)) = part.trim().rsplit_once(':') else { continue };
        let mut hops = a.trim().split('/');
        let root = hops.next().unwrap_or_default();
        let (Ok(mut addr), Ok(len)) = (
            u32::from_str_radix(root.trim().trim_start_matches("0x"), 16),
            n.trim().parse::<usize>(),
        ) else {
            println!("peek: {part:?} is not <hex addr>[/<dec off>]*:<len>");
            continue;
        };
        // Walk the chain, reporting each link. `continue 'part` is spelled as a flag because
        // the dump below is shared with the no-hop case.
        let mut broken = false;
        for hop in hops {
            let Ok(off) = hop.trim().parse::<u32>() else {
                println!("peek: {hop:?} is not a decimal offset in {part:?}");
                broken = true;
                break;
            };
            let at = addr.wrapping_add(off);
            let w = guest.peek(at, 4);
            let next = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
            println!("peek hop: [{at:#010x}] = {next:#010x}");
            if next == 0 {
                println!("peek: the chain in {part:?} hops through a NULL at {at:#010x} - stopping \
                          rather than dumping address 0, which reads as an unwritten region.");
                broken = true;
                break;
            }
            addr = next;
        }
        if broken {
            continue;
        }
        let bytes = guest.peek(addr, len);
        for (i, row) in bytes.chunks(32).enumerate() {
            let words: Vec<String> = row
                .chunks(4)
                .map(|c| {
                    let mut w = [0u8; 4];
                    w[..c.len()].copy_from_slice(c);
                    format!("{:08x}", u32::from_le_bytes(w))
                })
                .collect();
            println!("peek {:#010x}: {}", addr + i as u32 * 32, words.join(" "));
        }
    }
}

/// The window's GPU surface + the general GXM renderer. Presents a captured scene each
/// frame through the same `GxmRenderer` the browser canvas uses (so pixels match), held in
/// the headless oracle's [`vitaslop_native::GeneralRenderer`] so the window also does that
/// renderer's other two jobs: the guest's own small-target completions at `sceGxmEndScene`
/// ([`RetailGfx::completion_hook`]) and the write-back of small targets into guest memory
/// after each present ([`RetailGfx::present`]'s return). The
/// guest draws in 960x544 game space; the renderer projects against that and fills the
/// (possibly larger) window, stretching to fit.
pub(crate) struct RetailGfx {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    /// Shared with the guest's `sceGxmEndScene` hook, which completes small targets on the
    /// SAME renderer the frame presents through - its targets, caches and pipelines.
    renderer: Arc<Mutex<vitaslop_native::GeneralRenderer>>,
    /// The depth buffer the stage's frame renders against, and the stage size it was made for.
    depth: Option<((u32, u32), wgpu::TextureView)>,
    render_format: wgpu::TextureFormat,
    /// The guest's picture, rendered ONCE per guest frame into its stage at the guest's display
    /// size, then scaled onto the surface by every present - see [`Self::frame`].
    scaler: vitaslop_platform::present_scale::Scaler,
    /// How the stage is fitted to the window - the settings' `scaling`.
    scaling: vitaslop_frontend::settings::Scaling,
    /// Presents in a row that produced no surface texture - see [`acquire`], which is where
    /// this stops being a transient and becomes a black window nobody is told about.
    acquire_failures: u32,
    /// Set by the device-lost callback installed in `new`. `Some` means every GPU object this
    /// renderer holds is invalid and the run is over.
    lost: Arc<Mutex<Option<String>>>,
    /// Where to write the NEXT presented frame, read back off the swapchain texture itself - see
    /// [`RetailGfx::request_capture`]. `None` when nothing asked, or the surface cannot be copied.
    capture: Option<std::path::PathBuf>,
    /// Whether the surface was configured copyable (`COPY_SRC` - not every platform offers it).
    capturable: bool,
    /// Whether the NEXT capture reads the game's own picture (the stage: no letterbox, no
    /// overlay) rather than the window - the in-game menu's Screenshot.
    capture_game: bool,
    adapter_name: String,
    /// Milliseconds spent in each step of [`Self::present`], summed: `[acquire, encode, submit,
    /// write-back]` - the write-back waits for the GPU to finish the frame it reads from.
    pub(crate) timing: [f64; 4],
    /// The guest's `sceGxmEndScene` completions ([`Self::completion_hook`]), summed:
    /// `[calls, ms waiting for the renderer, ms rendering + reading back]`. They run on the
    /// guest's own thread, so every millisecond here is a millisecond the guest is not running.
    pub(crate) completions: Arc<Mutex<[f64; 3]>>,
}

impl RetailGfx {
    pub(crate) fn new(window: Arc<Window>) -> Result<RetailGfx, String> {
        let size = window.inner_size();
        let (w, h) = (size.width.max(1), size.height.max(1));

        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window).map_err(|e| format!("create_surface: {e}"))?;
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: Some(&surface),
            apply_limit_buckets: false,
        }))
        .map_err(|_| "no GPU adapter for the window surface".to_string())?;
        let adapter_name = adapter.get_info().name;

        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("vitaslop-desktop-gxm"),
            required_features: vitaslop_platform::gpu::wanted_features(&adapter),
            // Raise resolution-derived limits to the adapter's: a real title binds
            // textures past the 2048 downlevel floor (some titles have a ~2480px atlas).
            required_limits: vitaslop_platform::gpu::device_limits(&adapter),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("request_device: {e}"))?;

        // >>> A LOST DEVICE IS THE END OF THE RUN, AND IT SAYS SO IMMEDIATELY.
        //
        // The swapchain would eventually answer `Lost` and `acquire` would give up on that -
        // but only after seconds of rendering nothing, and with no word about WHY. Every object
        // built from a lost device is invalid, so there is nothing to salvage and nothing to
        // re-obtain without rebuilding the whole renderer against a guest that has moved on.
        // Checked at the top of `present` rather than panicking in the callback, which runs on
        // whatever thread the backend chose.
        let lost: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        {
            let sink = lost.clone();
            device.set_device_lost_callback(move |reason, message| {
                if let Ok(mut slot) = sink.lock()
                    && slot.is_none() {
                        *slot = Some(format!("{reason:?}: {message}"));
                    }
            });
        }

        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats[0];
        // The GXM color decode already yields final display-ready (sRGB-encoded) byte
        // values - the software oracle just writes them into an `Rgba8Unorm` PNG. If the
        // surface's preferred format is an sRGB variant (native Vulkan/DX usually prefer
        // `Bgra8UnormSrgb`), writing those straight values applies a SECOND sRGB encode
        // and washes the image out. Render through a non-sRGB view of the same surface so
        // the bytes land verbatim, matching the oracle. On WebGPU the preferred canvas
        // format is already non-sRGB, so this is a no-op there.
        let render_format = format.remove_srgb_suffix();
        let view_formats = if render_format == format { vec![] } else { vec![render_format] };
        // COPY_SRC where the platform offers it: what makes `request_capture` read back the
        // pixels the window actually SHOWED rather than a second render of them.
        let capturable = caps.usages.contains(wgpu::TextureUsages::COPY_SRC);
        let config = wgpu::SurfaceConfiguration {
            usage: if capturable {
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC
            } else {
                wgpu::TextureUsages::RENDER_ATTACHMENT
            },
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: w,
            height: h,
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats,
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let gxm = make_renderer(&device, &queue, render_format, &adapter_name);
        let scaler = vitaslop_platform::present_scale::Scaler::new(&device, render_format);
        Ok(RetailGfx {
            surface,
            device,
            queue,
            config,
            renderer: Arc::new(Mutex::new(gxm)),
            depth: None,
            render_format,
            scaler,
            scaling: vitaslop_frontend::settings::Scaling::Fit,
            acquire_failures: 0,
            lost,
            capture: None,
            capturable,
            capture_game: false,
            adapter_name,
            timing: [0.0; 4],
            completions: Arc::new(Mutex::new([0.0; 3])),
        })
    }

    pub(crate) fn resize(&mut self, w: u32, h: u32) {
        if w == 0 || h == 0 {
            return;
        }
        self.config.width = w;
        self.config.height = h;
        self.surface.configure(&self.device, &self.config);
    }

    /// `display` is the size the GUEST declared to `sceDisplaySetFrameBuf`, which is what
    /// the frame is projected against. See the `encode_chain` call below.
    /// Present a frame, then read back every small render target for the guest - the
    /// `(guest colour address, width, height, RGBA)` list `vitaslop_native::apply_rtt_writebacks`
    /// takes. Empty when the frame drew none (or `VITASLOP_GXM_RTT_WRITEBACK=0`), and when
    /// `fresh` is false: a repeat of a frame already presented only re-scales its stage, and
    /// its targets were read back the first time.
    pub(crate) fn present(
        &mut self,
        scenes: &[Scene],
        display: (u32, u32),
        presents: &[u32],
        fresh: bool,
    ) -> Result<Vec<(u32, u32, u32, Vec<u8>)>, String> {
        let game = if fresh { GameDraw::Fresh(scenes, display, presents) } else { GameDraw::Again };
        self.frame(game, |_, _, _, _, _| {})?;
        if !fresh {
            return Ok(Vec::new());
        }
        let t = Instant::now();
        let wb = self.rtt_writebacks();
        self.timing[3] += t.elapsed().as_secs_f64() * 1000.0;
        Ok(wb)
    }

    /// The frame rendered OFFSCREEN through this window's own renderer - its targets, caches and
    /// write-back state - at the guest's display size: what `VITASLOP_WINDOW_SHOT` saves.
    pub(crate) fn snapshot(&self, scenes: &[Scene], display: (u32, u32), presents: &[u32]) -> vitaslop_runtime::render::Framebuffer {
        let mut r = self.renderer.lock().unwrap_or_else(|e| e.into_inner());
        r.set_presented(presents);
        r.render_frame(scenes, display.0.max(1), display.1.max(1), CLEAR)
    }

    /// A NEW renderer on the same device, for a new title: the renderer reads several knobs
    /// (the GXP recompiler's switch among them) when it is MADE, and the shell makes its window before
    /// any title's settings are in the environment - so every shell run drew with the knobs of
    /// no title at all. MEASURED: a fighting title's main menu, whose background is a draw only
    /// the GXP recompiler can represent, came out as trails of older frames in the shell and
    /// clean in the `--game` window. Call it before the new guest's completion hook is
    /// installed (the hook holds the renderer it was given).
    pub(crate) fn rebuild_renderer(&mut self) {
        let gxm = make_renderer(&self.device, &self.queue, self.render_format, &self.adapter_name);
        self.renderer = Arc::new(Mutex::new(gxm));
        self.depth = None;
    }

    pub(crate) fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// How the game's picture is fitted to the window from the next present on.
    pub(crate) fn set_scaling(&mut self, scaling: vitaslop_frontend::settings::Scaling) {
        self.scaling = scaling;
    }

    /// Where in the window the game's picture is drawn, `(x, y, w, h)` in physical pixels -
    /// what the mouse-as-touch maps from.
    pub(crate) fn game_rect(&self) -> (u32, u32, u32, u32) {
        game_rect(self.scaling, (self.config.width, self.config.height))
    }

    /// [`Self::request_capture`] of the game's own picture: no letterbox bars, no overlay.
    pub(crate) fn request_game_capture(&mut self, path: std::path::PathBuf) -> bool {
        self.capture_game = true;
        self.request_capture(path)
    }

    /// Write the NEXT presented frame to `path` - the swapchain texture itself, after the frame
    /// and any overlay are drawn: exactly what the window shows, which an offscreen re-render
    /// ([`Self::snapshot`]) is not. Returns false when the surface is not copyable here.
    pub(crate) fn request_capture(&mut self, path: std::path::PathBuf) -> bool {
        if self.capturable {
            self.capture = Some(path);
        }
        self.capturable
    }

    /// Every small render target's pixels, read back for the guest after a frame that drew the
    /// game - see `GeneralRenderer::rtt_writebacks`.
    pub(crate) fn rtt_writebacks(&self) -> Vec<(u32, u32, u32, Vec<u8>)> {
        self.renderer.lock().unwrap_or_else(|e| e.into_inner()).rtt_writebacks()
    }

    /// The guest's `sceGxmEndScene` completion over this window's renderer - see
    /// `VitaState::complete_scene_now`. Install it on the guest the window presents.
    pub(crate) fn completion_hook(&self) -> Box<dyn FnMut(&[Scene]) -> Vec<(u32, u32, u32, Vec<u8>)> + Send> {
        let r = self.renderer.clone();
        let sums = self.completions.clone();
        Box::new(move |scenes| {
            let t0 = Instant::now();
            let mut renderer = r.lock().unwrap_or_else(|e| e.into_inner());
            let t1 = Instant::now();
            let build0 = vitaslop_platform::gpu::peek_pipeline_build_split();
            let out = renderer.complete_scenes(scenes);
            drop(renderer);
            let work_ms = t1.elapsed().as_secs_f64() * 1000.0;
            if let Ok(mut s) = sums.lock() {
                s[0] += 1.0;
                s[1] += (t1 - t0).as_secs_f64() * 1000.0;
                s[2] += work_ms;
            }
            // The guest WAITS on a completion (under the host lock), so a slow one stops the
            // whole emulator - its sound included. Named, with its shader work, like a slow
            // present.
            if work_ms > 50.0 {
                let b = vitaslop_platform::gpu::peek_pipeline_build_split();
                tracing::info!(
                    target: "vitaslop::status",
                    ms = work_ms as u64,
                    scenes = scenes.len(),
                    draws = scenes.iter().map(|s| s.draws.len()).sum::<usize>(),
                    translate_ms = (b.0 - build0.0) as u64,
                    module_ms = (b.1 - build0.1) as u64,
                    pipeline_ms = (b.2 - build0.2) as u64,
                    "slow guest completion"
                );
            }
            out
        })
    }

    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }
    pub(crate) fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
    pub(crate) fn render_format(&self) -> wgpu::TextureFormat {
        self.render_format
    }
    pub(crate) fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// One surface frame: the game's picture (or a clear, when there is none), then
    /// `overlay` on top in the same encoder - the shell draws its UI there. A LOST
    /// device is an `Err`, not a panic: every GPU object built from it is invalid and
    /// nothing this run draws can reach the screen, but the caller decides what to do.
    ///
    /// >>> A GUEST FRAME'S SCENES ARE ENCODED EXACTLY ONCE ([`GameDraw::Fresh`]), into the
    /// stage; every present after that until the next guest frame - a menu or overlay repaint,
    /// a resize, a pause - re-scales the stage ([`GameDraw::Again`]). Re-encoding was not merely
    /// wasted work: a title whose menu SAMPLES the previous displayed frame as its background
    /// (a feedback effect, the renderer's display images) had the effect applied once per
    /// encode, and the shell, which repaints for its overlay, drew a fighting title's main menu
    /// over trails of older frames that the `--game` window, encoding once, did not.
    pub(crate) fn frame(
        &mut self,
        game: GameDraw<'_>,
        overlay: impl FnOnce(&wgpu::Device, &wgpu::Queue, &mut wgpu::CommandEncoder, &wgpu::TextureView, (u32, u32)),
    ) -> Result<(), String> {
        if let Some(why) = self.lost.lock().ok().and_then(|s| s.clone()) {
            return Err(format!("the GPU device was lost ({why})"));
        }
        let t_acquire = Instant::now();
        let Some(frame) = acquire(
            &self.surface,
            &self.device,
            &self.config,
            &mut self.acquire_failures,
            ACQUIRE_FAILURE_LIMIT,
        ) else {
            return Ok(());
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.render_format),
            ..Default::default()
        });
        let t_encode = Instant::now();
        self.timing[0] += (t_encode - t_acquire).as_secs_f64() * 1000.0;
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let (fw, fh) = (frame.texture.width(), frame.texture.height());
        // >>> HELD FROM THE ENCODE THROUGH THE SUBMIT. The renderer recalls its staging belt at
        // the top of each chain, trusting that the previous chain's encoder has been SUBMITTED
        // (`GxmRenderer::gxp_staging`). On the parallel engine the guest's `sceGxmEndScene`
        // completes small targets on this same renderer from a worker thread, and one taken in
        // the gap between this encode and this submit recalled the chunks this encoder still
        // referenced - MEASURED: `Queue::submit ... StagingBelt staging buffer is still mapped`,
        // fatal, in the first overlapped baseball-title window run.
        let mut held = None;
        if let GameDraw::Fresh(scenes, display, presents) = game {
            // The new guest frame into the stage, at the guest's own display size.
            let (dw, dh) = (display.0.max(1), display.1.max(1));
            self.scaler.stage(&self.device, self.render_format, dw, dh);
            if self.depth.as_ref().map(|d| d.0) != Some((dw, dh)) {
                self.depth = Some(((dw, dh), make_depth(&self.device, dw, dh)));
            }
            let stage = self.scaler.current().expect("the stage was just made");
            let mut r = self.renderer.lock().unwrap_or_else(|e| e.into_inner());
            r.encode_present(&mut encoder, &stage.view, &self.depth.as_ref().unwrap().1, &stage.texture, scenes, presents, (dw, dh), CLEAR);
            held = Some(r);
        }
        let staged = self.scaler.current().is_some();
        match game {
            GameDraw::Fresh(..) | GameDraw::Again if staged => {
                let rect = game_rect(self.scaling, (fw, fh));
                self.scaler.encode_rect(&self.queue, &mut encoder, &view, rect);
            }
            _ => {
                let c = wgpu::Color { r: 11.0 / 255.0, g: 11.0 / 255.0, b: 18.0 / 255.0, a: 1.0 };
                let _ = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("shell clear"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(c), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
            }
        }
        // A game-only capture reads the stage - the picture at the guest's own size, no bars, no
        // overlay; a window capture (the rigs') reads the surface after the overlay.
        let game_only = std::mem::take(&mut self.capture_game);
        let game_tex = self.scaler.current().filter(|_| game_only && staged && !matches!(game, GameDraw::Clear)).map(|st| st.texture.clone());
        let mut overlay = Some(overlay);
        if game_tex.is_none()
            && let Some(o) = overlay.take()
        {
            o(&self.device, &self.queue, &mut encoder, &view, (fw, fh));
        }
        let source = game_tex.unwrap_or_else(|| frame.texture.clone());
        let capture = self.capture.take().filter(|_| self.capturable).map(|path| {
            let (fw, fh) = (source.width(), source.height());
            let bpr = (fw * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("window capture"),
                size: u64::from(bpr) * u64::from(fh),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture: &source, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(fh) } },
                wgpu::Extent3d { width: fw, height: fh, depth_or_array_layers: 1 },
            );
            (path, buf, bpr, fw, fh)
        });
        if let Some(o) = overlay.take() {
            o(&self.device, &self.queue, &mut encoder, &view, (fw, fh));
        }
        let t_submit = Instant::now();
        self.timing[1] += (t_submit - t_encode).as_secs_f64() * 1000.0;
        self.queue.submit([encoder.finish()]);
        drop(held);
        self.timing[2] += t_submit.elapsed().as_secs_f64() * 1000.0;
        if let Some((path, buf, bpr, fw, fh)) = capture {
            let bgra = matches!(self.render_format, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb);
            buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            if let Ok(view) = buf.slice(..).get_mapped_range() {
                let mut rgba = Vec::with_capacity((fw * fh * 4) as usize);
                for row in 0..fh as usize {
                    rgba.extend_from_slice(&view[row * bpr as usize..row * bpr as usize + fw as usize * 4]);
                }
                drop(view);
                if bgra {
                    for px in rgba.chunks_exact_mut(4) {
                        px.swap(0, 2);
                    }
                }
                for px in rgba.chunks_exact_mut(4) {
                    px[3] = 255;
                }
                let fb = vitaslop_runtime::render::Framebuffer { width: fw, height: fh, rgba };
                if let Err(e) = std::fs::write(&path, fb.to_png()) {
                    eprintln!("window capture: could not write {}: {e}", path.display());
                }
            }
            buf.unmap();
        }
        self.queue.present(frame);
        Ok(())
    }
}

/// The window's GXM renderer over `device`.
fn make_renderer(device: &wgpu::Device, queue: &wgpu::Queue, render_format: wgpu::TextureFormat, adapter_name: &str) -> vitaslop_native::GeneralRenderer {
    let mut gxm = vitaslop_native::GeneralRenderer::from_device(device.clone(), queue.clone(), render_format, adapter_name.to_string(), false);
    // ONE sample by default, because that is what the guest asks for. The display buffer's
    // render target is created `SCE_GXM_MULTISAMPLE_NONE` on every title measured here -
    // the console composites the front buffer at one sample - and the antialiasing the
    // title DOES ask for now happens where it asked for it, on the render targets it
    // created multisampled (`gpu::gxm_sample_count`).
    //
    // This used to default to 2, and the desktop defaulted differently from the browser,
    // which is the shape of bug that makes a phone look broken next to a review shot. It
    // was also not doing what it was believed to do: MEASURED on the front end, a 2x
    // supersampled GAME MODE differs from a 1x one by 3.31% of pixels and a mean of
    // 0.20/255, and its text edges come out very slightly SOFTER (mean |dx| 1.807 against
    // 1.900). Supersampling the display was never the answer to a sharpness complaint.
    //
    // `VITASLOP_SSAA` survives as a review instrument - it is what the software oracle's
    // parity probe compares against - not as a setting anything should ship with.
    let ssaa = std::env::var("VITASLOP_SSAA").ok().and_then(|s| s.parse::<u32>().ok()).filter(|&n| n >= 1).unwrap_or(1);
    gxm.set_supersample(ssaa);
    gxm
}

/// What a surface frame shows of the game - see [`RetailGfx::frame`].
#[derive(Clone, Copy)]
pub(crate) enum GameDraw<'a> {
    /// No game: the shell's own background.
    Clear,
    /// A NEW guest frame: its scenes, the guest's display size, and the buffers it flipped.
    Fresh(&'a [Scene], (u32, u32), &'a [u32]),
    /// The frame already staged, presented again.
    Again,
}

/// The rectangle of a `(sw, sh)` window the 960x544 picture is drawn into - the browser
/// player's rules (`player.js`): `Fit` is the largest 960:544 box, `Integer` the largest whole
/// multiple of 960x544 (falling back to `Fit` in a window too small for one), `Stretch` the whole
/// window. Centred, in physical pixels.
pub(crate) fn game_rect(scaling: vitaslop_frontend::settings::Scaling, (sw, sh): (u32, u32)) -> (u32, u32, u32, u32) {
    use vitaslop_frontend::settings::Scaling;
    let (sw, sh) = (sw.max(1), sh.max(1));
    let (w, h) = match scaling {
        Scaling::Stretch => return (0, 0, sw, sh),
        Scaling::Integer if sw >= GAME_W && sh >= GAME_H => {
            let k = (sw / GAME_W).min(sh / GAME_H).max(1);
            (GAME_W * k, GAME_H * k)
        }
        _ => {
            let k = (sw as f64 / GAME_W as f64).min(sh as f64 / GAME_H as f64);
            (((GAME_W as f64 * k).round() as u32).clamp(1, sw), ((GAME_H as f64 * k).round() as u32).clamp(1, sh))
        }
    };
    ((sw - w) / 2, (sh - h) / 2, w, h)
}

fn make_depth(device: &wgpu::Device, w: u32, h: u32) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: depth_format(),
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    tex.create_view(&Default::default())
}

/// Headless self-check of the retail path (NO window): load `dir`, optionally drive a
/// touch script through the shared input cell, and render the final scene via the
/// native GPU renderer (the same `GxmRenderer`) to `<shot_dir>/desktop.png`. This
/// exercises the whole load -> decrypt -> link -> transpile -> run -> input -> render
/// chain minus the winit window glue, so the desktop path is verifiable without a
/// display.
///
/// Env knobs (so one entry point serves any title without recompiling):
/// - `VITASLOP_HEADLESS_FRAMES` - display flips to run to (default 180). A title that
///   boots through intro/attract screens before its first interactive frame needs a
///   higher target.
/// - Input: `--playbook` / `--tape` drive it; with neither, the built-in tap script runs (the
///   historical title navigation), unless `VITASLOP_HEADLESS_NO_TAPS` is set, which runs
///   input-free to the title screen.
/// - `VITASLOP_HEADLESS_TIMING` - report per-frame GUEST cost (the emulated CPU work
///   behind one display flip) and the GPU cost of rendering the final captured scene.
/// >>> THE DEVICE BUDGET: THE USER'S PHONE'S LIMITS, ASSERTED ON THIS MACHINE.
///
/// # Why this exists
/// The user asked for it in the plainest terms - *"find a way to assert this without me running
/// on my phone"* - after a device dump carried four defects that a desktop run had been walking
/// past for weeks. The warnings panel is headed *"each one is a fix we owe"* and every one of
/// these was already in it; what was missing was anything that made a breach STOP a run rather
/// than scroll past in a log nobody greps.
///
/// # The trick that makes a desktop run able to answer a device question
/// It cannot answer the timing one. `queue.write_buffer` blocked for **208 ms** on the device
/// and reads **0.5 ms** here, and no amount of desktop measurement will close that - the GPU,
/// the driver and the staging path are all different. So the budget is not on the milliseconds.
///
/// The device supplies the RATE and this machine supplies the BYTES AND THE COUNTS, and those
/// halves are *identical on both machines* because they are properties of what this code
/// chooses to do, not of the hardware it lands on. A budget on the size of a write, or on the
/// number of draws that render with no uniform bank, is therefore exactly as true here as
/// there - and it fails here first, which is the only place it is cheap to fix.
///
/// # What is deliberately NOT here
/// The audio UNDERRUN the device reported (54% of one run) is a browser audio-thread figure and
/// this binary has no audio-out path at all. Putting a row here that silently reads zero would
/// be worse than having no row: it would report a PASS on a defect this machine cannot see.
/// That one needs the browser, and saying so is the honest form of the answer.
///
/// Returns whether anything breached. `VITASLOP_DEVICE_BUDGET=0` reports without failing.
fn report_device_budget() -> bool {
    let mut rows = vitaslop_platform::gpu::device_budget_rows();
    // The runtime's own row: a draw whose stage found the default uniform buffer reserved for a
    // DIFFERENT program, and so took the `sceGxmSetUniformDataF` SA bank instead.
    //
    // >>> REPORTED, NOT GATED, AND THE DIFFERENCE IS A CORRECTION I OWE THIS FILE.
    //
    // It was written here as `budget 0` on the strength of the warning's own wording - "renders
    // with NO uniform bank at all". That wording is WRONG about what the code does:
    // `current_vertex_uniform_src` returns `None` and `current_vertex_uniform_bytes` falls
    // straight through to `sa_bank_bytes`, so the draw renders with the SA bank, which for a
    // program whose uniforms really are set that way is the RIGHT bank and not a defect at all.
    //
    // The evidence says so too. A 12,000-frame A/B of `VITASLOP_GXM_STALE_UNIFORMS` over this
    // title - drop the binding versus keep it - came back **24 of 24 shots byte-identical**, and
    // eight of the nine titles report ZERO of these. A gate that fails a run on a number whose
    // two arms draw the same pixels is a gate that will be switched off the first week.
    //
    // So it stays a printed row with no verdict until someone shows a draw that NEEDED the
    // bound buffer and got the SA bank instead. What is NOT settled by that A/B: both arms can
    // be wrong the same way - a degenerate transform lands offscreen either way - so this is
    // "unproven", not "harmless". A baseball title's 3.3 million is 30% of its draws and wants an answer.
    let stale = vitaslop_runtime::host::stale_uniform_draws();
    rows.push(vitaslop_platform::gpu::BudgetRow {
        name: "draws on the SA-bank fallback",
        reading: format!("{stale}"),
        budget: "(reported)".into(),
        pass: true,
        why: "",
    });
    let failed: Vec<&vitaslop_platform::gpu::BudgetRow> =
        rows.iter().filter(|r| !r.pass).collect();
    println!(
        "\nDEVICE BUDGET - the user's device's limits, checked here. The device owns the RATE; \
         this machine owns the BYTES and the COUNTS, and those are the same on both."
    );
    for r in &rows {
        println!(
            "  {:<28} {:>12}   budget {:<10} {}",
            r.name,
            r.reading,
            r.budget,
            if r.pass { "ok" } else { ">>> BREACH" }
        );
    }
    for r in &failed {
        println!("  >>> {}: {}", r.name, r.why);
    }
    if failed.is_empty() {
        return false;
    }
    // A knob to report without failing, for a run taken deliberately over a known breach - and
    // VALUE-sensitive, so the only way to switch the gate off is to say so explicitly.
    !matches!(std::env::var("VITASLOP_DEVICE_BUDGET").as_deref(), Ok("0"))
}

/// - `VITASLOP_HEADLESS_SHOT_EVERY` - also write `<shot_dir>/fNNNNNN.png` every N display
///   flips, so one run shows the whole boot SEQUENCE rather than only its last frame.
/// - `VITASLOP_HEADLESS_SHOT_FROM` / `VITASLOP_HEADLESS_SHOT_TO` - restrict those shots to an
///   inclusive frame window (default: the whole run). A defect that lives in a TRANSITION -
///   a fade, a wipe, a one-frame flash - is invisible at any interval coarse enough to cover
///   a boot, and every-frame-from-boot is gigabytes of stored-deflate PNG. An empty window is
///   an ERROR rather than a run that quietly writes nothing.
/// - `VITASLOP_HEADLESS_RENDER_FROM` - begin RENDERING at this frame while still WRITING only
///   inside the shot window (default: `SHOT_FROM`, i.e. the two coincide as before). Render
///   history is state: a title that paints a small target at a screen transition and samples
///   it for the next thousand frames renders wrong out of a window that starts after the
///   paint, with nothing in the log to say so. `RENDER_FROM=0` buys a faithful dense
///   sequence for one full replay's render cost.
///
/// NOTE what the timing does and does not measure. The guest advances every frame but the
/// scene is RENDERED ONCE, at the end - so a wall-clock total over a headless run is CPU
/// only, and dividing it by the frame count says nothing about the render. The two costs
/// are reported separately for that reason. Neither is a frame rate on its own: a title
/// sitting on a menu waiting for input costs almost nothing per frame, so a number
/// measured there is not a gameplay number.
/// Print the guest-CPU frame-cost distribution and the one-off render cost.
///
/// Reported as PERCENTILES over the whole run and separately over the last 300 frames,
/// because a headless run is two different workloads glued together: a boot sequence that
/// does heavy one-off work, then whatever screen it settles on. The median of the tail is
/// the closest thing here to "what a frame costs on this screen", and it is only a frame
/// RATE if the title is actually doing work on that screen rather than idling for input.
/// One rendered frame of the shot window: what it cost, what it drew, and what the encoder
/// had to CREATE for it. See [`report_hiccups`].
struct Hiccup {
    frame: u64,
    guest_ms: f64,
    render_ms: f64,
    scenes: usize,
    draws: usize,
    pipelines_built: u64,
    tex_uploaded: u64,
    tex_upload_bytes: u64,
    bind_groups_built: u64,
    buffer_bytes: u64,
}

impl Hiccup {
    fn total_ms(&self) -> f64 {
        self.guest_ms + self.render_ms
    }
}

/// Name the frames that HITCHED, with the two halves of each one's cost side by side.
///
/// # Why a ranked list and not another percentile
/// `report_frame_timing` already prints p50/p95/max over the run, and a hiccup is exactly what
/// that cannot describe: a distribution says how often an expensive frame happens, never which
/// one or why, and a max is one number with no context attached. A player reporting "little
/// hiccups" is reporting a handful of named frames, so this prints those frames -
/// [[vitaslop-a-range-is-not-a-distribution]] applies to a p95 as much as to a min/max.
///
/// Rows are ranked by TOTAL (guest + render) because that is what a frame costs, and both halves
/// are printed because they have opposite fixes. The scene and draw counts sit on the same row so
/// a frame that costs 5x while drawing 5x as much - which is work, not a hiccup - can be told
/// apart from one that costs 5x drawing the same thing, which is not.
///
/// The BASELINE is the median of the same window, not of the run: a window inside a race and a
/// window over a boot are different workloads, and a ratio against the wrong one is meaningless.
fn report_hiccups(rows: &[Hiccup]) {
    if rows.len() < 8 {
        // Under a handful of frames there is no baseline to be an outlier against, and ranking
        // three frames by cost is just printing them.
        return;
    }
    let mut totals: Vec<f64> = rows.iter().map(Hiccup::total_ms).collect();
    totals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = totals[totals.len() / 2];
    let mut worst: Vec<&Hiccup> = rows.iter().collect();
    worst.sort_by(|a, b| b.total_ms().partial_cmp(&a.total_ms()).unwrap_or(std::cmp::Ordering::Equal));
    // How much of the window is spent in frames that cost more than twice the median - the one
    // number that says whether the hitches are a curiosity or the experience.
    let spikes: Vec<&&Hiccup> = worst.iter().filter(|r| r.total_ms() > 2.0 * median).collect();
    let window_ms: f64 = totals.iter().sum();
    let spike_ms: f64 = spikes.iter().map(|r| r.total_ms()).sum();
    println!(
        "hiccups: {} frames rendered in the shot window, median {median:.2} ms/frame; {} frames \
         cost MORE THAN 2x that and they are {:.1}% of the window's time",
        rows.len(),
        spikes.len(),
        100.0 * spike_ms / window_ms.max(1e-9),
    );
    println!(
        "hiccups: the 12 most expensive frames. `built` is what the encoder had to CREATE for \
         that frame - a pipeline, a texture upload, a bind group - and it is what separates a \
         hitch that will not repeat from one that will."
    );
    for r in worst.iter().take(12) {
        println!(
            "hiccups:   f{:06}  guest {:7.2} + render {:7.2} = {:7.2} ms ({:5.1}x median)  \
             {:2} scenes / {:4} draws  built: {} pipelines, {} textures ({:.2} MB), \
             {} bind groups, {:.2} MB buffers",
            r.frame,
            r.guest_ms,
            r.render_ms,
            r.total_ms(),
            r.total_ms() / median.max(1e-9),
            r.scenes,
            r.draws,
            r.pipelines_built,
            r.tex_uploaded,
            r.tex_upload_bytes as f64 / (1024.0 * 1024.0),
            r.bind_groups_built,
            r.buffer_bytes as f64 / (1024.0 * 1024.0),
        );
    }
    // And the same counters over the WHOLE window, so a per-frame row can be read as "this
    // frame's share" rather than as a number on its own.
    let (p, t, b) = rows.iter().fold((0u64, 0u64, 0u64), |a, r| {
        (a.0 + r.pipelines_built, a.1 + r.tex_uploaded, a.2 + r.bind_groups_built)
    });
    println!(
        "hiccups: over the whole window the encoder built {p} pipelines, uploaded {t} textures \
         and built {b} bind groups"
    );
    // ...and what those pipeline builds actually SPENT, split into the two halves that have
    // different fixes. A 2.5-second first frame is not actionable until it says which half.
    let (link_ms, module_ms, create_ms) = vitaslop_platform::gpu::take_pipeline_build_split();
    let pre_ms = vitaslop_platform::gpu::take_precompile_ms();
    println!(
        "hiccups: the pipeline builds of the WHOLE RUN cost {link_ms:.0} ms in OUR translation \
         (USSE -> IR -> WGSL text) + {module_ms:.0} ms compiling that WGSL + {create_ms:.0} ms \
         creating pipelines, IN the frame that drew them, plus {pre_ms:.0} ms compiling WGSL \
         AHEAD of any draw (when the guest's shader patcher named the pair, which is where the \
         device does its shader work). The three have unrelated fixes: the first is our Rust, \
         the second is the driver's front end (and falls with the OPERATIONS a module performs, \
         not with its source bytes), the third also needs that draw's blend, depth, cull, format \
         and sample count and cannot be moved without them."
    );
}

fn report_frame_timing(
    frame_ms: &[f64],
    cold_render_ms: f64,
    warm_render_ms: &[f64],
    split: vitaslop_native::RenderSplit,
    // Encode counters already taken per frame by the hiccup log, folded back in so this
    // report still covers the whole run.
    enc_window: &vitaslop_platform::gpu::EncodeWork,
    // ...and HOW MANY FRAMES those are, which the divisor was missing.
    //
    // >>> THIS IS THE `encode work/frame` INFLATION, FIXED. The counters covered the warm
    // re-renders PLUS the whole shot window and were divided by the warm re-renders alone, so
    // every per-frame figure in that line read about 2.7x high on a baseball title - "1797
    // draws" for a frame of ~586, with the bytes, the calls and the bind-group counts inflated
    // in step. A count instrument that over-reports is worse than none when the thing it is
    // used for is RANKING [[vitaslop-a-drop-count-needs-its-draw-count]].
    enc_window_frames: u64,
) {
    if frame_ms.is_empty() {
        println!("timing: no frames advanced");
        return;
    }
    let pct = |v: &[f64], p: f64| -> f64 {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        s[(((s.len() - 1) as f64) * p).round() as usize]
    };
    let total: f64 = frame_ms.iter().sum();
    let tail = &frame_ms[frame_ms.len().saturating_sub(300)..];
    println!(
        "timing: guest CPU over {} frames - total {:.0} ms, p50 {:.2} ms, p95 {:.2} ms, max {:.2} ms",
        frame_ms.len(),
        total,
        pct(frame_ms, 0.50),
        pct(frame_ms, 0.95),
        pct(frame_ms, 1.0)
    );
    println!(
        "timing: guest CPU over the last {} frames - p50 {:.2} ms ({:.0} fps if CPU-bound), p95 {:.2} ms",
        tail.len(),
        pct(tail, 0.50),
        1000.0 / pct(tail, 0.50).max(1e-6),
        pct(tail, 0.95)
    );
    println!(
        "timing: GPU render of the final scene - cold {cold_render_ms:.1} ms (builds pipelines, \
         compiles shaders, uploads textures)"
    );
    if !warm_render_ms.is_empty() {
        let p50 = pct(warm_render_ms, 0.50);
        println!(
            "timing: GPU render of the final scene - warm p50 {:.2} ms ({:.0} fps if GPU-bound), \
             p95 {:.2} ms over {} samples",
            p50,
            1000.0 / p50.max(1e-6),
            pct(warm_render_ms, 0.95),
            warm_render_ms.len()
        );
    }
    // WHERE the warm render went. A total says the recompiler path is slower than the
    // fixed-function one; only the split says whether that is per-draw CPU work building GPU
    // objects or the GPU genuinely shading more, and those call for opposite fixes.
    let p = split.phases;
    println!(
        "timing: warm render split - build {:.2} ms (scene decode, CPU), encode {:.2} ms (CPU), \
         submit+wait {:.2} ms (contains the GPU)",
        split.build_ms, split.encode_ms, split.submit_ms
    );
    // >>> EVERY PHASE, AND THE RESIDUAL, BECAUSE THREE OF THEM ACCOUNTED FOR 30% OF `encode`.
    //
    // This printed `prepare`, `upload` and `pass` only. MEASURED on a baseball title's gameplay
    // frame: `encode 6.60 ms` against `prepare 1.25 + upload 0.52 + pass 0.22` = 1.99, leaving
    // **4.61 ms - 70% of the phase - with no instrument on it at all**, and nothing in the
    // output said so. `EncodePhases` was already carrying the other seven fields; they simply
    // were not printed, so every reading of "where does encode go" for this title was made from
    // the smallest third of it.
    //
    // The RESIDUAL is the load-bearing part, not the new names: a phase table is only an
    // argument if it accounts for the thing it divides, which is the same rule `PrepareSplit`
    // states for itself. If it is large, the next phase to add is unknown and guessing at one
    // is what this line exists to prevent.
    //
    // >>> AND `arena` AND `ubo-bind-groups` ARE **INSIDE** `upload`, WHICH THIS SUM USED TO
    // >>> DOUBLE-COUNT. `t_upload` brackets the whole of step 2 in `encode_pass` and the arena
    // and uniform-bind-group stopwatches are nested within it, so adding them to `upload` made
    // NAMED bigger than the work and the residual correspondingly smaller: on the baseball
    // frame `1.68 ms of 6.90` was really `1.32`, i.e. 81% unnamed rather than 76%. An
    // over-reported NAMED is the one error a residual line cannot survive, because it is the
    // direction that makes the table look complete.
    let named = p.prepare_ms + p.upload_ms + p.pass_ms + p.precompile_ms + p.retire_ms + p.resident_ms;
    println!(
        "timing: encode phases - prepare {:.2} ms, upload {:.2} ms (of which arena {:.2} \
         = create {:.2} + write {:.2}, ubo-bind-groups {:.2}), pass {:.2} ms, precompile {:.2} ms, \
         retire {:.2} ms, resident {:.2} ms over {} recompiled + {} fixed-function draws; \
         NAMED {:.2} ms of encode {:.2} ms, RESIDUAL {:.2} ms ({:.0}%)",
        p.prepare_ms,
        p.upload_ms,
        p.arena_ms,
        p.arena_create_ms,
        p.arena_write_ms,
        p.ubo_bg_ms,
        p.pass_ms,
        p.precompile_ms,
        p.retire_ms,
        p.resident_ms,
        p.gxp_draws,
        p.fixed_draws,
        named,
        split.encode_ms,
        split.encode_ms - named,
        100.0 * (split.encode_ms - named) / split.encode_ms.max(1e-9),
    );
    // >>> ...AND WHERE THE RESIDUAL IS, WHICH IS THE LINE THAT REPLACES GUESSING AT THE NEXT
    // >>> PHASE NAME. See `EncodePhases::chain_head_ms`.
    //
    // `encode_chain` is HEAD + LOOP + TAIL by construction, and the loop is the `encode_pass`
    // calls plus the per-scene RTT setup around them, so these four numbers are the residual
    // BROKEN DOWN rather than four more spans somebody chose. `unplaced` is what is left after
    // all of it, and it is work OUTSIDE `encode_chain` - the command-encoder creation and the
    // timestamp resolve - which is a different question from the one the old residual posed.
    let chain = p.chain_head_ms + p.scene_loop_ms + p.chain_tail_ms;
    let head_other = p.chain_head_ms - (p.precompile_ms + p.retire_ms + p.resident_ms);
    let loop_other = p.scene_loop_ms - p.pass_wall_ms;
    let pass_other = p.pass_wall_ms - (p.prepare_ms + p.upload_ms + p.pass_ms + p.negw_ms);
    println!(
        "timing: encode residual split - chain head {:.2} ms (cache sweeps {:.2} + frame scans \
         {:.2} + rtt bookkeeping {:.2}, other {:.2}), scene loop {:.2} ms (of it {:.2} OUTSIDE the passes: \
         RTT ensure/snapshot/depth-convert setup), passes {:.2} ms wall (clip verdict {:.2} ms \
         over {} vertex programs INTERPRETED, other unnamed {:.2}: the dest-blend scan, \
         summaries), chain tail {:.2} ms (diagnostics, display blit, resolve, texture flush); \
         chain {:.2} ms of encode {:.2} ms, unplaced {:.2} ms",
        p.chain_head_ms,
        p.head_sweep_ms,
        p.head_scan_ms,
        p.head_rtt_ms,
        head_other - (p.head_sweep_ms + p.head_scan_ms + p.head_rtt_ms),
        p.scene_loop_ms,
        loop_other,
        p.pass_wall_ms,
        p.negw_ms,
        p.clip_measures,
        pass_other,
        p.chain_tail_ms,
        chain,
        split.encode_ms,
        split.encode_ms - chain,
    );
    // ...and WHAT `build` did, in counts. The browser prints the same line from the same
    // counters, so "build costs 21 ms there and 1.6 ms here" can be answered by comparing
    // work instead of comparing two machines' clocks.
    let n = warm_render_ms.len().max(1) as u64;
    // >>> AND THE SAME DIVISOR, BECAUSE `build work` HAD THE SAME BUG AND IT WAS WORSE:
    // `take_build_work` is drained ONCE, here, so it holds every render of the run - the shot
    // window, the cold render and the warm re-renders - and dividing by the warm re-renders
    // alone inflated it exactly as `encode work` was inflated. The two lines are read against
    // each other, so one being right and the other not is its own trap.
    let frames = n + enc_window_frames;
    println!("timing: {}", vitaslop_runtime::render::take_build_work().line(frames));
    // ...and what `encode` did, in the same units, for the same reason. `encode` is 84% of the
    // browser's render on a burst frame and the three phase timings do not say what is IN it -
    // upload volume and per-call boundary overhead live in the same phase and have opposite
    // fixes. The browser prints this identical line, which is what makes the two comparable.
    let mut enc = vitaslop_platform::gpu::take_encode_work();
    enc.add(enc_window);
    // The DIVISOR has to cover both halves - see `enc_window_frames`. `build work` above needs
    // no such correction: `take_build_work` is not drained by the hiccup log, so what it holds
    // is the warm re-renders only.
    println!("timing: {}", enc.line(frames));
    // ...and how much of that upload was the SAME BYTES as last frame - see
    // `gpu::arena_repeat_probe`. Silent unless the probe is on.
    let (repeated, total) = vitaslop_platform::gpu::take_arena_repeat();
    if total > 0 {
        println!(
            "timing: arena upload repeat - {:.2} MB of {:.2} MB ({:.0}%) written into the geometry \
             arenas was BYTE-IDENTICAL to what the same arena was given last frame, over {} \
             render(s). A high share is geometry that should be RESIDENT and is being re-uploaded; \
             a low one means residency cannot help here.",
            repeated as f64 / (1024.0 * 1024.0),
            total as f64 / (1024.0 * 1024.0),
            100.0 * repeated as f64 / total as f64,
            frames,
        );
    }
    // ...and inside `prepare`, which is most of `encode`, WHERE. Only when asked for: the split
    // reads a clock six times a draw, which is affordable here and is not in the browser.
    //
    // This reader sees the WARM RE-RENDER LOOP only - the shot window drains the same counters
    // per frame for its own report. One scene rendered sixty times hits every cache, so read
    // this as the floor: the hashing and the arena copies are real per-frame costs and the
    // repack is priced at zero here in a way a moving frame's is not.
    let prep = vitaslop_platform::gpu::take_prepare_split();
    if !prep.is_empty() {
        println!("timing: warm re-render {}", prep.line(n));
        // >>> THE TWO INSTRUMENTS MUST AGREE, AND WHEN THEY DO NOT, SAY SO HERE.
        //
        // `encode phases`' `prepare_ms` is ONE stopwatch over the prepare loop, folded per pass
        // into `chain_phases`. `PrepareSplit::total_ns` is the sum of a per-DRAW `Drop` guard
        // inside the same function. A sum of parts CANNOT exceed the wall time of the loop that
        // contains them, so a large ratio either way is an instrument defect, not a finding -
        // and MEASURED on a baseball title's gameplay frame it is **10x** (`prepare 1.25 ms`
        // against a split TOTAL of 13.50 ms for the same single render), with the draw counts
        // disagreeing 3x alongside it (586 against 1797).
        //
        // That matters because `key` is 63-81% of the split and is the obvious thing to
        // optimise next - and this area already contains one REFUTED optimisation that was
        // aimed by a count instead of a phase (see the redundant-state note in `gpu.rs`). A
        // phase table nobody can trust is how that mistake gets made twice, so the check rides
        // beside the numbers rather than in a comment someone has to find.
        let split_ms = prep.total_ns as f64 / n.max(1) as f64 / 1.0e6;
        let loop_ms = p.prepare_ms;
        let (hi, lo) = if split_ms > loop_ms { (split_ms, loop_ms) } else { (loop_ms, split_ms) };
        if lo > 0.0 && hi / lo > 2.0 {
            println!(
                "timing: >>> PREPARE INSTRUMENTS DISAGREE {:.1}x - `encode phases` says {:.2} ms \
                 over {} gxp draws, the per-draw split says {:.2} ms over {:.0} draws, for the \
                 SAME renders. A sum of per-draw parts cannot exceed the wall time of the loop \
                 around them. DO NOT rank phases off either number until this is settled; one \
                 of the two is measuring a different span.",
                hi / lo,
                loop_ms,
                p.gxp_draws,
                split_ms,
                prep.draws as f64 / n.max(1) as f64,
            );
        }
    }
    // >>> THE VERTEX INTERN'S TWO OUTCOMES, AND THE THIRD ONE THAT LOOKS LIKE THE SECOND.
    //
    // A hit hands the renderer the buffer it already holds, so every cache downstream keyed on
    // identity hits too. A miss copies. A COLLISION is a miss on a key the index already held -
    // two meshes whose 64-word fingerprints agree - and it evicts the other mesh, so both are
    // copied every frame for ever while their contents never changed. Only the last one is a
    // defect, and it is invisible in the other two. Needs `VITASLOP_PERF`.
    if vitaslop_runtime::perf::enabled() {
        let (_, hits, _) = vitaslop_runtime::perf::read(vitaslop_runtime::perf::Phase::DrawVertexInternHit);
        let (_, coll, _) = vitaslop_runtime::perf::read(vitaslop_runtime::perf::Phase::DrawVertexInternCollide);
        println!(
            "timing: vertex intern - {hits} hit(s), {coll} MISS(es) on a key the index already              held (fingerprint collisions - each one costs both meshes their identity)"
        );
    }
    println!("timing: {}", vitaslop_runtime::render::decode_by_format_line());
    let (bg_hit, bg_new) = vitaslop_platform::gpu::take_sampler_bg_counts();
    println!(
        "timing: sampler bind groups - {:.1} reused / {:.1} BUILT per render",
        bg_hit as f64 / n as f64,
        bg_new as f64 / n as f64,
    );
    // WHICH host calls the run made, when the profiler is on. The browser prints the same report
    // from the same counters; this path did not print it at all, so the one engine that can be
    // driven by a playbook in a loop could not answer "which NIDs" without going through the
    // interactive session. The only way to spend less at the host-call boundary is to cross it
    // fewer times, and that needs the ranking.
    if vitaslop_runtime::knobs::flag("VITASLOP_DBG_CALLSITES") {
        println!("{}", vitaslop_runtime::vita::call_sites_report(25));
    }
    // The honest caveat, printed rather than left to the reader: a guest that is waiting for
    // input does no work, so a low per-frame CPU cost on a menu is not a gameplay figure.
    println!(
        "timing: NOTE the CPU figures are whatever the title was doing on this screen - if it \
         was idling on a menu they are not a gameplay frame rate."
    );
}

/// How many extra renders of the captured scene to time for the warm figure. Enough to get a
/// stable median past the first-render pipeline/upload cost, cheap enough to always run.
const WARM_RENDER_SAMPLES: usize = 60;

/// What drives a headless run's input instead of the built-in taps.
pub enum Play {
    /// A playbook (`vitaslop-playbook`), which also records `<shot-dir>/playbook.tape`.
    Playbook(PathBuf),
    /// A tape a playbook run recorded, replayed input frame for input frame.
    Tape(PathBuf),
}

/// The running determinism signature at frame `f`, as the browser prints it: `sigtrace` every
/// `VITASLOP_SIGNATURE_EVERY` frames, and at the one `VITASLOP_FRAME_DIGEST=<frame>[:<draw>]`
/// frame a digest per scene (and that draw's lane hashes and vertex floats), so a cross-engine
/// difference is located to a frame, then a pass, then a draw. Same text as the browser, so
/// the two logs diff line for line.
fn trace_signature(cap: &vitaslop_runtime::capture::Capture, f: u64) {
    let every = signature_every();
    if every == 0 || f == 0 || !f.is_multiple_of(every) {
        return;
    }
    let (scenes, egress, calls) = cap.stream_counts();
    let s = vitaslop_native::observe::signature(cap);
    println!("sigtrace f{f} {s:#018x} scenes={scenes} egress={egress} calls={calls}");
    let knob = std::env::var("VITASLOP_FRAME_DIGEST").unwrap_or_default();
    let mut parts = knob.split(':');
    if parts.next().and_then(|n| n.trim().parse::<u64>().ok()) != Some(f) {
        return;
    }
    let shapes = cap.frame_scene_shapes();
    let d: Vec<String> = cap
        .frame_scene_digests()
        .iter()
        .zip(shapes.iter())
        .map(|(h, (n, a, fmt))| format!("{h:#018x}/draws={n}/surf={a:#x}:{fmt}"))
        .collect();
    println!("framedigest f{f} [{}]", d.join(" "));
    let last = cap.frame_scene_digests().len().saturating_sub(1);
    if let Some(di) = parts.next().and_then(|d| d.trim().parse::<usize>().ok()) {
        if let Some((lanes, hs)) = cap.draw_lane_hashes(last, di) {
            let l: Vec<String> = hs.iter().enumerate().map(|(i, h)| format!("{i}:{h:#010x}")).collect();
            println!("lanehash f{f} s{last} d{di} lanes={lanes} {}", l.join(" "));
        }
        if let Some((stride, len, vals)) = cap.draw_vertex_floats(last, di, 64) {
            println!("drawbytes f{f} s{last} d{di} stride={stride} len={len} {vals:?}");
        }
    }
}

/// `VITASLOP_SIGNATURE_EVERY=<n>`: print the RUNNING determinism signature every `n` frames, as
/// `sigtrace f<frame> <hash>` (see [`RetailGuest::trace_signature`]). Two runs that disagree at
/// the end disagree from some FIRST frame on, and bisecting for it costs a pair of runs per
/// halving; this prints it for free. Setting it also asks for the signature to be computed.
fn signature_every() -> u64 {
    vitaslop_runtime::knobs::var("VITASLOP_SIGNATURE_EVERY").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0)
}

/// Wall-clock milliseconds since the first call, for a playbook's per-phase speed.
fn wall_ms() -> f64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
}

/// A title the guest may start: its id and the directory its import was written to.
#[derive(Clone, Debug)]
pub struct InstalledApp {
    pub title_id: String,
    pub dir: PathBuf,
}

impl InstalledApp {
    /// The imported title in `dir`, named by its own `param.sfo`.
    pub fn at(dir: &Path) -> Result<InstalledApp, String> {
        let sfo = dir.join("files").join("sce_sys").join("param.sfo");
        let bytes = std::fs::read(&sfo).map_err(|e| format!("{}: {e}", sfo.display()))?;
        let title_id = vitaslop_runtime::ingest::sfo::title_id(&bytes)
            .ok_or_else(|| format!("{}: names no title id", sfo.display()))?;
        Ok(InstalledApp { title_id, dir: dir.to_path_buf() })
    }
}

/// The directory of the installed app a launch named. It was accepted against this same list.
fn launched_dir(apps: &[InstalledApp], title_id: &str) -> Result<PathBuf, String> {
    apps.iter()
        .find(|a| a.title_id == title_id)
        .map(|a| a.dir.clone())
        .ok_or_else(|| format!("launched {title_id}, which is not among the installed apps"))
}

/// Start the playbook engine for `play` (or for discovery alone, which records calls while
/// the built-in input runs). Before the guest is built, so the first pad read is seen.
fn start_play(play: Option<&Play>, discover: bool, dir: &Path) -> Result<(), String> {
    use vitaslop_playbook::engine;
    let mode = if vitaslop_native::smp::enabled() { "real-speed (SMP)" } else { "deterministic (one-baton)" };
    // The title's own id, from its param.sfo - the directory name of an extracted dump says
    // nothing (they are all called `extracted`).
    // An extracted dump keeps it under `files/`; a plain app tree at its root.
    let title = [dir.join("files").join("sce_sys"), dir.join("sce_sys")]
        .iter()
        .find_map(|d| std::fs::read(d.join("param.sfo")).ok())
        .and_then(|sfo| vitaslop_runtime::ingest::sfo::title_id(&sfo))
        .unwrap_or_else(|| dir.display().to_string());
    let header = vec![("title".to_string(), title), ("mode".to_string(), mode.to_string())];
    match play {
        Some(Play::Playbook(path)) => {
            let source = std::fs::read_to_string(path).map_err(|e| format!("read playbook {}: {e}", path.display()))?;
            let name = vitaslop_playbook::playbook_name(path);
            println!("headless: input is the PLAYBOOK {name} ({mode})");
            let opts = engine::StartOpts { name, header, discover, wall_ms: Some(wall_ms), drives_input: true };
            engine::start(opts, &source, Some(Box::new(vitaslop_playbook::lua_mlua::MluaVm::new())))
        }
        Some(Play::Tape(path)) => {
            let text = std::fs::read_to_string(path).map_err(|e| format!("read tape {}: {e}", path.display()))?;
            let tape = vitaslop_playbook::tape::Tape::parse(&text)?;
            println!("headless: input is the TAPE {} ({mode})", path.display());
            engine::start_tape(tape, path.display().to_string(), discover, Some(wall_ms))
        }
        // Discovery with no playbook: an empty one, so the engine is running to record calls;
        // the run's own input (the built-in taps) still drives it.
        None => {
            let opts = engine::StartOpts {
                name: "(discover)".into(),
                header,
                discover,
                wall_ms: Some(wall_ms),
                drives_input: false,
            };
            engine::start(opts, "", Some(Box::new(vitaslop_playbook::lua_mlua::MluaVm::new())))
        }
    }
}

pub fn headless_check(
    mut dir: PathBuf,
    shot_dir: PathBuf,
    // `--save-dir <root>`: keep the guest's own saved state across runs, under
    // `<root>/<title>/`. OFF by default here on purpose - a headless run is the render and
    // timing oracle, and a save read back in changes what the title draws.
    save_dir: Option<PathBuf>,
    // `--addons <root>`: install the add-ons under it (see `RetailGuest::mount_addons`).
    mut addons: Option<PathBuf>,
    // `--repatch <dir>`: lay that rePatch overlay over the title (see `ingest::repatch`).
    mut repatch: Option<PathBuf>,
    // `--app <dir>`, repeated: the other titles installed on this console, which a launcher
    // lists and starts (see `RetailGuest::install_apps`).
    apps: Vec<InstalledApp>,
    // `--playbook` / `--tape`: what drives input; `--discover`: record the
    // call table cues are found from. See `vitaslop-playbook`.
    play: Option<Play>,
    discover: bool,
) -> Result<(), String> {
    let input: SharedInput = Arc::new(Mutex::new(DesktopInput::default()));
    // Say which way input is being driven, unconditionally. "Did the script apply" was
    // previously answerable only by recognising the final screenshot.
    if play.is_none() {
        println!("headless: input is the built-in tap script (no playbook or tape given)");
    }
    // The playbook engine starts BEFORE the guest exists, so it sees the very first pad read.
    if play.is_some() || discover {
        start_play(play.as_ref(), discover, &dir)?;
    }
    // Screenshots a playbook asked for, written from the next rendered frame.
    let mut play_shots: Vec<String> = Vec::new();
    // The display frame the playbook finished on: the run stops a frame later, so a shot it
    // asked for last is still written.
    let mut play_over_at: Option<u64> = None;
    let mut guest = RetailGuest::new_with_exec(&dir, input.clone(), None, repatch.as_deref())?;
    if let Some(root) = addons.as_deref() {
        guest.mount_addons(root)?;
    }
    guest.install_apps(&apps)?;
    if let Some(root) = save_dir.as_deref() {
        guest.persist_to(root, &dir)?;
    }
    let target: u64 = std::env::var("VITASLOP_HEADLESS_FRAMES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(180);
    println!("headless: loaded (build {:.0} ms), running to frame {target}...", guest.build_ms);

    // >>> THE STALL WATCHDOG (`VITASLOP_STALL_WATCHDOG=<seconds>`).
    //
    // Armed AFTER the load, because the load is legitimately tens of seconds (13 s of build on
    // one title) and no display frame flips during it - a watchdog armed before it would fire
    // on the transpiler every time. Everything from here on is supposed to be producing frames.
    //
    // Said out loud either way: "the run is under a 120 s watchdog" and "the run is not" are
    // both things the reader of a log needs, and only one of them is visible from an absence.
    match vitaslop_native::watchdog::spawn(&format!("{} / {}", dir.display(), match &play {
        Some(_) => "playbook",
        None => "built-in taps",
    }))? {
        true => println!(
            "headless: STALL WATCHDOG armed at {} s - if no frame flips for that long the run dumps what the guest is calling and stops with exit {}.",
            vitaslop_native::watchdog::budget_secs()?.unwrap_or(0),
            vitaslop_native::watchdog::STALL_EXIT_CODE
        ),
        false => println!(
            "headless: no stall watchdog (set VITASLOP_STALL_WATCHDOG=<seconds> to arm one; without it a guest that spins hangs this run forever)."
        ),
    }

    // The built-in tap script (title menu navigation): used only when no playbook drives
    // input and taps are not disabled. (active_from, active_until, x, y) - a sticky tap held
    // across a few frames then released.
    let use_builtin_taps = play.is_none() && std::env::var_os("VITASLOP_HEADLESS_NO_TAPS").is_none();
    let taps = [
        (12u64, 19u64, 450u16, 674u16),
        (30, 37, 230, 230),
        (80, 87, 930, 674),
        (112, 121, 1620, 376),
        (128, 137, 630, 870),
    ];
    // Per-frame guest cost, in milliseconds, when timing is on. Kept per frame rather than
    // as a running total so the report can separate the typical frame from the worst one - a
    // mean over a run that includes boot (or an idle menu) describes neither.
    let timing = std::env::var_os("VITASLOP_HEADLESS_TIMING").is_some();
    // Periodic GPU shots (`VITASLOP_HEADLESS_SHOT_EVERY=N`). Without this the headless path
    // renders exactly one frame - the last - which answers "what is on screen at frame N"
    // and nothing else. A title being brought up moves through a SEQUENCE (legal notice,
    // attract, title, menu), and finding the frame a given screen lives on by bisecting on
    // one final shot per run costs a whole boot per guess. The renderer is built once and
    // reused, so the extra cost is one render per sampled frame.
    //
    // Note this renders through `GeneralRenderer`, the same GPU path as the final shot, so
    // a sampled frame is directly comparable to it - and to the browser, which shares the
    // renderer. The software rasterizer is NOT used here and could not show a title whose
    // draws are fragment-shader passes.
    let shot_every: u64 = std::env::var("VITASLOP_HEADLESS_SHOT_EVERY")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    // The WINDOW the periodic shots apply to (`VITASLOP_HEADLESS_SHOT_FROM` /
    // `..._SHOT_TO`, inclusive, defaulting to the whole run). What this exists for is the
    // class of defect that lives in a TRANSITION - a fade, a wipe, a one-frame flash -
    // which a sampling interval coarse enough to survive a whole boot steps straight over.
    // Shooting every frame from boot instead is not the answer: these PNGs are written with
    // stored (uncompressed) deflate, so a 1400-frame run is gigabytes. A window makes
    // `SHOT_EVERY=1` affordable exactly where the question is.
    let shot_from: u64 = std::env::var("VITASLOP_HEADLESS_SHOT_FROM")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let shot_to: u64 = std::env::var("VITASLOP_HEADLESS_SHOT_TO")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(u64::MAX);
    if shot_to < shot_from {
        return Err(format!(
            "VITASLOP_HEADLESS_SHOT_TO={shot_to} is before VITASLOP_HEADLESS_SHOT_FROM={shot_from}, \
             so the window is empty and the run would silently write no shots"
        ));
    }
    // >>> `VITASLOP_HEADLESS_RENDER_FROM=<frame>` - START RENDERING EARLIER THAN THE FIRST
    // >>> WRITTEN SHOT, because a narrow window is not a faithful picture of this title.
    //
    // The window above bounds BOTH what is rendered and what is written, and that conflation
    // has a measured cost. MEASURED on a baseball title (`hit1`, shots every 4 from f11280): every
    // player model is BLOWN OUT white-yellow, and in a full replay of the same input the
    // same batter is the grey-and-blue uniform the device shows. Nothing in the log says a
    // layer is stale - the draw counts agree - because the thing that is missing is a
    // 128x128 ambient probe atlas this title paints at a screen transition long before the
    // window and reads back on the CPU every frame after it (see `apply_rtt_writebacks`).
    // Render history IS state here, and starting it at the frame you want to look at throws
    // that state away.
    //
    // Rendering from frame 0 always is not the answer either - that is the fifteen minutes a
    // window exists to avoid. So: render from here, WRITE inside the window. Set it to 0 for
    // a faithful dense sequence at one full-replay's render cost, and leave it unset (=
    // `SHOT_FROM`) for the cheap rig, which is still right for anything that does not read a
    // target painted before the window.
    let render_from: u64 = std::env::var("VITASLOP_HEADLESS_RENDER_FROM")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(shot_from);
    if render_from > shot_from {
        return Err(format!(
            "VITASLOP_HEADLESS_RENDER_FROM={render_from} is after \
             VITASLOP_HEADLESS_SHOT_FROM={shot_from}, so the first shots would be written out \
             of frames that were never rendered"
        ));
    }
    // `VITASLOP_CALLSITES_WINDOW=<from>-<to>`: clear the call-site histogram at display frame
    // `from` and print it at `to`, so the ranking describes those frames and not the boot.
    //
    // The end-of-run report below is cumulative, and a cumulative tally cannot rank STEADY
    // work: boot is thousands of frames of loading, and its call mix is a different program
    // from the one a frame rate is made of. That has mis-ranked this project's host-call list
    // repeatedly - the fix has always been "sample twice and difference", and nobody does,
    // because it costs two runs. One window costs none.
    let callsite_window: Option<(u64, u64)> = match std::env::var("VITASLOP_CALLSITES_WINDOW") {
        Err(_) => None,
        Ok(s) => {
            let (a, b) = s.split_once('-').ok_or_else(|| {
                format!("VITASLOP_CALLSITES_WINDOW={s} is not <from>-<to>")
            })?;
            let from: u64 = a.trim().parse().map_err(|_| format!("bad window start in {s:?}"))?;
            let to: u64 = b.trim().parse().map_err(|_| format!("bad window end in {s:?}"))?;
            if to <= from {
                return Err(format!(
                    "VITASLOP_CALLSITES_WINDOW={s} ends at or before it starts, so it would \
                     report an empty window"
                ));
            }
            if !vitaslop_runtime::knobs::flag("VITASLOP_DBG_CALLSITES") {
                return Err(
                    "VITASLOP_CALLSITES_WINDOW needs VITASLOP_DBG_CALLSITES=1 - nothing records \
                     call sites without it, so the window would report nothing"
                        .into(),
                );
            }
            Some((from, to))
        }
    };
    // The idle attribution at the call-site window's open, so its close can print the
    // window's own figure - see `idle_attribution_since`.
    let mut idle_at_window_open: Vec<(vitaslop_runtime::host::IdleOwner, u64, u64)> = Vec::new();
    // Shared with the guest's `sceGxmEndScene` hook (below): a small render target a title
    // reads on the CPU is completed there, on THIS renderer, so the probe sees the same cube
    // and targets the frame render built. See `VitaState::complete_scene_now`.
    let periodic_shared: std::sync::Arc<std::sync::Mutex<Option<vitaslop_native::GeneralRenderer>>> =
        std::sync::Arc::new(std::sync::Mutex::new(None));
    // Every guest this run boots gets it, the one an exec or a launch puts in the first's place
    // included.
    let install_hook = |guest: &RetailGuest| {
        if periodic_shared.lock().unwrap().is_none() {
            return;
        }
        let hook_renderer = periodic_shared.clone();
        guest.install_complete_scene_hook(Box::new(move |scenes| {
            let mut g = hook_renderer.lock().unwrap_or_else(|e| e.into_inner());
            let Some(r) = g.as_mut() else { return Vec::new() };
            r.complete_scenes(scenes)
        }));
    };
    if shot_every > 0 || play.is_some() {
        std::fs::create_dir_all(&shot_dir).map_err(|e| format!("mkdir: {e}"))?;
        *periodic_shared.lock().unwrap() =
            Some(vitaslop_native::GeneralRenderer::new().ok_or("no GPU adapter")?);
        install_hook(&guest);
    }
    let mut frame_ms: Vec<f64> = Vec::new();
    // >>> THE HICCUP LOG: per-frame `(frame, guest ms, render ms, scenes, draws)` for every
    // frame INSIDE the shot window, where the renderer runs on every frame rather than only on
    // the sampled ones.
    //
    // A percentile distribution says a run has expensive frames; it never says WHICH frame or
    // WHY, and "the run has a p99 of 40 ms" is not something anyone can act on. A hiccup is one
    // named frame, and the two halves next to each other are what separate a guest stall (a
    // streamed load, a GC sweep, a lock) from a render stall (a pipeline built mid-race, a
    // texture transcode, a scene that suddenly carries three times the draws). The draw and
    // scene counts are on the same row for the same reason: a frame that costs 5x while drawing
    // 5x as much is not a hiccup, it is work.
    //
    // Outside the shot window nothing is rendered, so a row there would report a render cost of
    // zero and read as a guest-only frame. Only the window is logged.
    let mut hiccups: Vec<Hiccup> = Vec::new();
    // The last reported heap figure and the frame it was taken on, so a jump can name the
    // interval it happened in rather than only the frame it was noticed on.
    let mut last_heap_mb = vitaslop_platform::heap::live_peak_mb().0;
    let mut last_heap_frame = 0u64;
    // The run peak already reported, so only a frame that RAISES it says so.
    let mut last_peak_mb = vitaslop_platform::heap::live_peak_mb().1;
    // Encode counters folded up across the window's per-frame takes, so the run-total report
    // below still sees every one of them. `take_encode_work` RESETS, and the hiccup rows need
    // per-frame deltas, so the two readers have to cooperate rather than race.
    let mut enc_total = vitaslop_platform::gpu::EncodeWork::default();
    // The same, for the sub-phases INSIDE `prepare` (`VITASLOP_PREPARE_SPLIT=1`). Folded up
    // over the WINDOW rather than read from the warm re-render loop, because the warm loop
    // renders one scene sixty times: its packed-vertex cache hits every time, so it prices the
    // hashing and the arena copies honestly and prices the REPACK at zero. A race frame moves
    // its geometry, and this is the reader that sees that.
    let mut prep_total = vitaslop_platform::gpu::PrepareSplit::default();
    let mut prep_frames = 0u64;
    // The same counters over the window's STEADY frames only - see the drain site.
    let mut prep_steady = vitaslop_platform::gpu::PrepareSplit::default();
    let mut steady_frames = 0u64;
    loop {
        // >>> A PROCESS REPLACEMENT. The guest halted on `sceAppMgrLoadExec` of one of its own
        // app's executables: boot that one in its place, with the same input, and
        // keep going - the new process's frames count from zero, exactly as a new process's do.
        if guest.finished()
            && let Some(path) = guest.take_exec_request()
        {
            println!("headless: frame {}: the title exec'd {path} - booting it", guest.frames());
            guest = RetailGuest::new_with_exec(&dir, input.clone(), Some(&path), repatch.as_deref())?;
            install_hook(&guest);
            vitaslop_playbook::engine::on_new_program();
            if let Some(root) = addons.as_deref() {
                guest.mount_addons(root)?;
            }
            guest.install_apps(&apps)?;
            if let Some(root) = save_dir.as_deref() {
                guest.persist_to(root, &dir)?;
            }
        }
        // >>> ANOTHER TITLE. A launcher asked the system to start an installed app: that one is
        // this run from here on, with the same input, its frames from zero. The add-ons and the
        // overlay named on the command line were the FIRST title's.
        if let Some(l) = guest.take_launch() {
            println!("headless: frame {}: launched {} (param {:?}) - booting it", guest.frames(), l.title_id, l.param);
            guest.flush_save(true);
            dir = launched_dir(&apps, &l.title_id)?;
            (addons, repatch) = (None, None);
            // The old guest goes first: two titles' memory at once is a peak neither needs.
            drop(guest);
            guest = RetailGuest::new_with_exec(&dir, input.clone(), None, None)?;
            guest.set_app_param(&l.param);
            install_hook(&guest);
            vitaslop_playbook::engine::on_new_program();
            guest.install_apps(&apps)?;
            if let Some(root) = save_dir.as_deref() {
                guest.persist_to(root, &dir)?;
            }
        }
        if guest.frames() >= target || guest.finished() || play_over_at.is_some_and(|at| guest.frames() > at + 1) {
            break;
        }
        let f = guest.frames();
        // >>> WHAT THE RUST HEAP HOLDS, EVERY 250 FRAMES, ALWAYS.
        //
        // The browser's own panel prints `memory_size(0)`, a page count that never falls, and on
        // one title it read 68 MB for nine thousand frames and 3,412 MB thirty frames later -
        // against wasm32's 4,096 MB ceiling. A page count cannot say what happened in those
        // thirty frames. LIVE bytes can, because they come back down: a rise that falls is a
        // working set and a rise that stays is a leak, and the PEAK beside it is what a wasm
        // heap took pages for and can never return. This is the desktop reader of the same
        // counters the panel now carries, so a residency A/B can be run here in a minute
        // instead of on a phone. See `vitaslop_platform::heap`.
        //
        // Printed on a schedule AND on a JUMP: a 250-frame interval put two samples inside a
        // 100-frame render window and read 270 MB then 2,481 MB, which says a step happened
        // and nothing about where. A 64 MB move since the last line is the pathology this is
        // looking for, so it reports itself.
        {
            let (live, peak) = vitaslop_platform::heap::live_peak_mb();
            // >>> AND WHICH FRAME RAISED THE RUN'S PEAK. A peak that stands 2 GB above the
            // largest LIVE figure ever printed is a WITHIN-FRAME transient, and a per-frame
            // live sample cannot see one at all: it is allocated and freed between two prints.
            // On wasm32 a transient costs the device its address space permanently, so it is
            // worth exactly as much as a leak.
            if peak > last_peak_mb {
                println!(
                    "headless: frame {f} | RUST HEAP PEAK raised to {peak} MB (live here is {live} MB - the difference is a transient INSIDE this frame)"
                );
                last_peak_mb = peak;
            }
            let jumped = live.abs_diff(last_heap_mb) >= 64;
            if f % 250 == 0 || jumped {
                println!(
                    "headless: frame {f} | RUST HEAP live {live} MB, peak {peak} MB{}",
                    if jumped { format!(" | JUMPED {} MB since frame {last_heap_frame}", live as i64 - last_heap_mb as i64) } else { String::new() },
                );
                // ...and WHAT is holding it, whenever the figure moved. The renderer's cache
                // line is the browser panel's `RENDERER CACHES`, which the desktop never
                // printed - so an unbounded cache could be found only from a device dump, on
                // the one engine where a run costs a minute and the OS reports the process's
                // working set.
                // >>> ON THE SCHEDULE TOO, NOT ONLY ON A HEAP JUMP. The caches this line prices
                // are mostly GPU objects, which the RUST heap cannot see at all: the recompiler's
                // texture VIEW cache was measured on the user's device holding 343 MB of GPU
                // texture behind a rust-heap figure that never moved, so the one trigger this
                // line had could never fire for the cache it exists to watch.
                if jumped || f % 250 == 0 {
                    if let Some(r) = periodic_shared.lock().unwrap().as_ref() {
                        println!("headless: frame {f} | {}", r.cache_sizes());
                    }
                    if jumped {
                        println!("headless: frame {f} | snapshot caches: {}", vitaslop_runtime::host::snapshot_cache_report());
                    }
                }
                // ...and WHO holds it, when the ledger is armed (`VITASLOP_HEAP_TRACE`): the
                // named caches on one title summed to 200 MB under a 2,400 MB live figure.
                for line in vitaslop_platform::heap::large_live_report(12) {
                    println!("headless: frame {f} | heap holder: {line}");
                }
                last_heap_mb = live;
                last_heap_frame = f;
            }
        }
        if let Some((from, to)) = callsite_window {
            if f == from {
                vitaslop_runtime::vita::reset_call_sites();
                idle_at_window_open = guest.idle_attribution_raw();
                println!("callsites: window {from}..{to} OPEN (counts before this are discarded)");
            }
            if f == to {
                // The idle clock's owners over the SAME window, beside the calls: a park
                // reached without a host call (an inlined wait, a display flip) is invisible
                // to the call tally and visible here, and a cumulative figure cannot say
                // whether the parking happens in these frames at all.
                println!(
                    "callsites: window {from}..{to} = {} display frames\n{}{}",
                    to - from,
                    vitaslop_runtime::vita::call_sites_report(30),
                    guest.idle_attribution_since(&idle_at_window_open)
                );
            }
        }
        let in_shot_window = f >= shot_from && f <= shot_to;
        // Rendering starts at `render_from` (= `shot_from` unless asked otherwise) and stops
        // where the writes do: past `shot_to` nothing is looked at again, so the history has
        // nobody left to serve.
        let in_render_window = f >= render_from && f <= shot_to;
        // The size the guest declared for THIS frame. It is read per frame rather than once
        // because a title changes it: one front end presents 640x368 and its world 960x544,
        // through the same three buffers.
        let display = guest.display_size();
        // >>> RENDER EVERY FRAME IN THE WINDOW, WRITE ONLY THE SAMPLED ONES.
        //
        // # A sampled render is not a faithful picture, and the way it fails is invisible
        // A render target is guest memory: it keeps what was last written into it, and a title
        // routinely paints something ONCE - at a screen transition - and samples it for the next
        // thousand frames. The renderer serves that from `rtt_rendered` plus the targets still
        // resident from earlier frames, so a target is only correct here if this process actually
        // RENDERED the frame that painted it.
        //
        // Rendering only at the sampling interval breaks exactly that. MEASURED on one
        // title's event briefing: sampled every 500 frames, the whole menu background is
        // BLACK; rendering the 500 frames up to the same flip contiguously, it is the light
        // grey panel the browser draws and the device draws. Nothing in the shot, the log or
        // the scene composition says a layer is missing - the draw counts are identical (8
        // scenes / 49 draws either way), because the guest submitted the same work and it was
        // OUR history that was empty.
        //
        // So every frame inside the window is rendered and only the sampled ones are written.
        // The window is the knob that keeps this affordable: it is already there to make
        // `SHOT_EVERY=1` cheap enough to catch a one-frame flash, and it now also bounds the
        // cost of being faithful. Outside the window nothing is rendered, exactly as before.
        let mut render_ms = 0.0f64;
        let mut frame_shape = (0usize, 0usize);
        // Rendered pixels that have to reach GUEST memory, collected while the scenes are
        // still borrowed and applied below once they are not.
        let mut writeback: Vec<(u32, u32, u32, Vec<u8>)> = Vec::new();
        // A playbook run renders EVERY frame (the rule above: a shot is only faithful when the
        // frames before it were rendered), and writes when its cadence or the playbook asks.
        let renders = shot_every > 0 || play.is_some();
        // A playbook watching the screen (`cue.pixels`) is handed every rendered frame.
        let pixels = play.is_some() && vitaslop_playbook::engine::wants_pixels();
        let periodic_due = shot_every > 0 && in_shot_window && f % shot_every == 0;
        let writes_this_frame = periodic_due || !play_shots.is_empty();
        // >>> THE CLOCK IS READ BEFORE THE RENDERER IS LOCKED. It takes the HOST lock, and a guest
        // thread inside `sceGxmEndScene` holds the host lock while it waits for the renderer (the
        // complete-scene hook above) - so under SMP, reading it with `periodic` held deadlocked
        // both: one playbook run hung for good right after writing its last shot.
        let shot_clock = writes_this_frame.then(|| (guest.clock_us(), guest.clock_sources()));
        let mut periodic = periodic_shared.lock().unwrap_or_else(|e| e.into_inner());
        if let (Some(r), true) = (periodic.as_mut(), renders && in_render_window && !writes_this_frame) {
            let scenes = guest.current();
            if !scenes.is_empty() {
                frame_shape = (scenes.len(), scenes.iter().map(|s| s.draws.len()).sum());
                let t = std::time::Instant::now();
                r.set_presented(guest.current_presents());
                let fb = r.render_frame(scenes, display.0, display.1, CLEAR);
                render_ms = t.elapsed().as_secs_f64() * 1000.0;
                if pixels {
                    vitaslop_playbook::engine::on_frame_pixels(fb.width, fb.height, &fb.rgba);
                }
                writeback = r.rtt_writebacks();
            }
        }
        if let (Some(r), true) = (periodic.as_mut(), writes_this_frame) {
            let scenes = guest.current();
            // The frame's COMPOSITION, taken while the scenes are borrowed and printed below
            // with the clock. A frame that loses most of its picture from one flip to the next
            // is either the guest drawing less or us placing less, and those are opposite bugs
            // - these two counts separate them without another run. The scene and surface
            // REPORTS cannot: they dedupe by design, so they say nothing about a given frame.
            let scene_count = scenes.len();
            let draw_count: usize = scenes.iter().map(|s| s.draws.len()).sum();
            // ...and WHICH scenes, by the colour address each one rasterises into, in the
            // order the guest submitted them. A count says a frame changed shape; only the
            // addresses say whether a pass APPEARED, whether it targets the display buffer or
            // an offscreen, and which pass is the one that stopped contributing. The scene
            // reports above cannot answer that - they fire once per surface for a whole run.
            let composition: Vec<String> = scenes
                .iter()
                .map(|s| match &s.color {
                    Some(c) => format!("{:#x}:{}", c.data_addr, s.draws.len()),
                    // A scene with no resolvable colour surface renders NOWHERE, and one of
                    // those is already known to be load-bearing on this title (a later pass
                    // samples its depth). Name it rather than letting it read as absent.
                    None => format!("NO-COLOUR:{}", s.draws.len()),
                })
                .collect();
            frame_shape = (scene_count, draw_count);
            if !scenes.is_empty() {
                vitaslop_runtime::capsule::maybe_write_frame(scenes, display.0, display.1, CLEAR, f as u64);
                let t = std::time::Instant::now();
                r.set_presented(guest.current_presents());
                let fb = r.render_frame(scenes, display.0, display.1, CLEAR);
                render_ms = t.elapsed().as_secs_f64() * 1000.0;
                writeback = r.rtt_writebacks();
                if pixels {
                    vitaslop_playbook::engine::on_frame_pixels(fb.width, fb.height, &fb.rgba);
                }
                // Written at PANEL size whatever the guest declared, so a shot sequence is
                // comparable frame to frame and against the browser. `scaled_to` is a copy
                // when the two already agree, which is every title but one.
                let fb = fb.scaled_to(GAME_W, GAME_H);
                let png = fb.to_png();
                if periodic_due {
                    let path = shot_dir.join(format!("f{f:06}.png"));
                    std::fs::write(&path, &png).map_err(|e| format!("write png: {e}"))?;
                }
                for name in play_shots.drain(..) {
                    let path = shot_dir.join(format!("{name}.png"));
                    std::fs::write(&path, &png).map_err(|e| format!("write png: {e}"))?;
                    println!("headless: playbook shot {name} at f{f} -> {}", path.display());
                }
            }
            // The guest clock beside the frame, so its LOCAL rate is visible. A run-total
            // ratio of 1.00x hides a stretch that ran five times fast against a stretch
            // that stalled, and a title paced off the clock behaves very differently in
            // the two.
            let (clock_us, (clk_q, clk_topup, clk_idle)) = shot_clock.unwrap_or_default();
            println!(
                "shot f{f:06}: guest clock {:.3}s ({:.3}s quanta + {:.3}s topup + {:.3}s idle), \
                 {scene_count} scenes / {draw_count} draws [{}] flipped=[{}]",
                clock_us as f64 / 1e6,
                clk_q as f64 / 1e6,
                clk_topup as f64 / 1e6,
                clk_idle as f64 / 1e6,
                composition.join(" "),
                // The buffer(s) the GUEST flipped this frame, beside the scene targets. The
                // renderer presents the LAST scene's target; a title whose flipped buffer is
                // not that target is showing a different image from the one this shot holds,
                // and only this line can say so.
                guest
                    .current_presents()
                    .iter()
                    .map(|a| format!("{a:#x}"))
                    .collect::<Vec<_>>()
                    .join(" "),
            );
        }
        // The rendered pixels of any small render target go back to GUEST memory now, with the
        // scenes no longer borrowed. A title that reads texels out of a target it drew - this
        // one's ambient probe is a 128x128 grid it indexes on the CPU - otherwise reads its own
        // allocator poison. See `vitaslop_native::apply_rtt_writebacks`.
        // Released BEFORE the guest advances: the `sceGxmEndScene` hook takes this lock.
        drop(periodic);
        if !writeback.is_empty() {
            let scenes = guest.current().to_vec();
            vitaslop_native::apply_rtt_writebacks(
                &writeback,
                &scenes,
                |a, n| guest.read_guest(a, n),
                |a, b| guest.write_guest(a, b),
            );
        }
        if use_builtin_taps {
            let touch = taps
                .iter()
                .find(|(a, b, _, _)| f >= *a && f < *b)
                .map(|(_, _, x, y)| TouchFrame::single(*x, *y));
            input.lock().unwrap().touch = touch;
        }
        if timing {
            let t = std::time::Instant::now();
            guest.advance();
            let guest_ms = t.elapsed().as_secs_f64() * 1000.0;
            frame_ms.push(guest_ms);
            if in_shot_window && periodic_shared.lock().unwrap().is_some() {
                // The encode counters THIS frame moved. A hitch with a pipeline build in it and
                // a hitch with a megabyte of texture in it look identical in milliseconds and
                // need different fixes, and neither is visible in a run total.
                let e = vitaslop_platform::gpu::take_encode_work();
                hiccups.push(Hiccup {
                    frame: f,
                    guest_ms,
                    render_ms,
                    scenes: frame_shape.0,
                    draws: frame_shape.1,
                    pipelines_built: e.pipelines_built,
                    tex_uploaded: e.tex_uploaded,
                    tex_upload_bytes: e.tex_upload_bytes,
                    bind_groups_built: e.bind_groups_built,
                    buffer_bytes: e.buffer_bytes,
                });
                enc_total.add(&e);
                let ps = vitaslop_platform::gpu::take_prepare_split();
                // >>> A FRAME THAT BUILT SOMETHING IS NOT A STEADY FRAME, AND THE MEAN CANNOT
                // >>> SEE THE DIFFERENCE.
                //
                // `key`'s stopwatch spans the pipeline-cache lookup AND, on a miss, the BUILD -
                // shader compile, `create_render_pipeline`, the lot. One frame of this window
                // built 153 pipelines and cost 359 ms; averaged over 101 frames that alone is
                // ~6 ms/frame of `key`, which is how a phase that costs a steady frame almost
                // nothing came to be 61% of the table and the obvious thing to go and optimise.
                // So the same counters are accumulated a SECOND time over the frames that built
                // NOTHING, and that is the line to rank a steady gameplay frame off.
                if e.pipelines_built == 0 && e.tex_uploaded == 0 {
                    prep_steady.add(&ps);
                    steady_frames += 1;
                }
                prep_total.add(&ps);
                prep_frames += 1;
            }
        } else {
            guest.advance();
        }
        // The playbook's per-display-frame work: timeouts a game that stopped reading the pad
        // would never reach, its log, the shots it asked for (written from the next render).
        if play.is_some() || discover {
            use vitaslop_playbook::engine;
            engine::on_display_frame(guest.frames(), guest.clock_us());
            for ev in engine::take_events() {
                match ev {
                    engine::Event::Log(line) => println!("{line}"),
                    engine::Event::Shot(name) => play_shots.push(name),
                }
            }
            if play.is_some() && play_over_at.is_none() && engine::status() != Some(engine::Status::Running) {
                play_over_at = Some(guest.frames());
            }
        }
    }
    // The playbook's verdict, its tape and its report, beside the shots.
    let play_failed = match vitaslop_playbook::engine::finish() {
        Some(report) => {
            let text = report.render_text();
            print!("{text}");
            std::fs::create_dir_all(&shot_dir).map_err(|e| format!("mkdir: {e}"))?;
            std::fs::write(shot_dir.join("playbook.txt"), &text).map_err(|e| format!("write report: {e}"))?;
            if matches!(play, Some(Play::Playbook(_))) {
                let tape = shot_dir.join("playbook.tape");
                std::fs::write(&tape, report.tape.render()).map_err(|e| format!("write tape: {e}"))?;
                println!("headless: tape -> {}", tape.display());
            }
            match (&play, &report.status) {
                (Some(_), vitaslop_playbook::engine::Status::Failed(m)) => Some(m.clone()),
                (Some(_), vitaslop_playbook::engine::Status::Running) => {
                    Some(format!("the run ended at frame {} before the playbook did", guest.frames()))
                }
                _ => None,
            }
        }
        None => None,
    };
    // Block-visit histogram (`VITASLOP_BLOCK_HIST=<top>`, with `VITASLOP_TRACE_BLOCKS=lo-hi`
    // emitting the hooks). It was only reachable from the boot-probe test, which cannot
    // drive a title past its menus - so the one case it is built for, "the title reached screen N and
    // stopped", could not be measured at all. Restrict the hook range to the suspect
    // functions and the tail of the recorded sequence IS the stuck loop.
    if let Ok(top) = std::env::var("VITASLOP_BLOCK_HIST") {
        vitaslop_native::dump_block_hist(top.trim().parse().unwrap_or(40));
    }
    // Sampler-unit bindings dropped at capture time, ranked by cause. Unconditional: a
    // dropped unit is why a recompiled shader falls back, and the per-cause reports are
    // deduped so only this says which cause is worth fixing first.
    vitaslop_runtime::host::report_texture_drops();
    // How many vblank wait loops were parked rather than spun through. Silent when none
    // were, which is the reading for a title that does not wait that way.
    vitaslop_runtime::host::report_vblank_spin_parks();
    vitaslop_runtime::host::report_yield_elision();
    // What the NGS mix carried, and how much of it was audible.
    vitaslop_runtime::vita::at9::report_mix();
    // >>> AND WHICH VERTEX PLAN EACH PIPELINE GOT. This census existed only as a BROWSER PANEL
    // line, so the one host that can run every title in a batch could not read it - and the
    // per-pipeline status lines beside it quote only the FIRST subject, so counting them
    // answers nothing. Sizing "how many pipelines copy the guest's row rather than binding it"
    // needed a browser session per title; it is one headless run now.
    println!("timing: {}", vitaslop_platform::gpu::vertex_plan_census_line());
    // >>> AND WHERE THE GUEST-CPU MILLISECONDS WENT, BY PHASE - see `perf::table`. Same gap as
    // the census above: the counters are engine-agnostic and native times with `Instant`, but
    // the only formatter was the browser's panel, so `VITASLOP_PERF=1` on a headless run
    // printed nothing at all. Divide every row by its entry count before believing it.
    for line in vitaslop_runtime::perf::table() {
        println!("timing: phase {line}");
    }
    // >>> THE DEVICE BUDGET. See `report_device_budget`.
    let device_budget_failed = report_device_budget();
    // Each guest memory space, and above all its allocs against its frees - a pool that only
    // ever fills is a release path this engine does not implement, and one that churns is the
    // title's own business. The warning on a failed allocation guesses between those two; this
    // is the measurement.
    for line in guest.mspace_report() {
        println!("{line}");
    }
    // `VITASLOP_CPU_SHARE=1`: who got the CPU, and how many threads were READY when the
    // scheduler handed the baton on. The second half is what the game clock divides by
    // (the device runs three of them at once), so a clock that looks wrong on a loading
    // screen is answered here or nowhere.
    //
    // ...and ALWAYS when the run ended in a guest error, knob or no knob. A guest fault is
    // almost always a question about ordering - which thread published what before which
    // other thread read it - and the CPU share plus the runnable histogram are the only
    // description of the schedule this run leaves behind. Asking for it after the fact costs
    // a whole replay, and on a fault whose frame moves with the clock that replay is not
    // guaranteed to reproduce the same fault.
    if std::env::var_os("VITASLOP_CPU_SHARE").is_some() || guest.error().is_some() {
        print!("{}", guest.scheduler_report());
    }
    // VITASLOP_DUMP_STDOUT=<path>: write everything the GUEST logged to fd 1/2 this run.
    // Written before the error check, because a run that ended in a trap or a hang is exactly
    // the one whose log matters most.
    if let Ok(path) = std::env::var("VITASLOP_DUMP_STDOUT") {
        let bytes = guest.guest_stdout();
        let len = bytes.len();
        std::fs::write(&path, bytes).map_err(|e| format!("write guest stdout: {e}"))?;
        println!("headless: wrote {len} bytes of GUEST log to {path}");
    }
    // Also before the error check, and for the same reason: a guest fault is the run whose
    // memory you most need to look at. `VITASLOP_PEEK` used to be evaluated only after a
    // clean render, so the one question it exists to answer - "what was in that record when
    // the guest dereferenced it" - was the one question it could not be asked. It reads guest
    // memory and prints; it cannot fail the run.
    peek_regions(&guest);
    if let Some(e) = guest.error() {
        return Err(format!("guest error at frame {}: {e}", guest.frames()));
    }
    // ...and AFTER it, because a guest fault is the more fundamental failure and reporting a
    // budget breach instead of it would name the symptom over the cause. The report itself has
    // already printed either way; this is only what makes the exit code carry it, which is the
    // whole point of a gate. `VITASLOP_DEVICE_BUDGET=0` reports without failing, for a run
    // deliberately taken over a known breach.
    if device_budget_failed {
        return Err("DEVICE BUDGET breached - see the panel above. This is a defect the user's \
                    device would feel and this machine cannot time; the budget is on the SIZE \
                    and the COUNT, which are the same on both."
            .into());
    }
    let scenes = guest.current().to_vec();
    if scenes.is_empty() {
        return Err("no scene captured".into());
    }

    let mut renderer = vitaslop_native::GeneralRenderer::new().ok_or("no GPU adapter")?;
    let render_t = std::time::Instant::now();
    let display = guest.display_size();
    let fb = renderer.render_frame(&scenes, display.0, display.1, CLEAR);
    let cold_render_ms = render_t.elapsed().as_secs_f64() * 1000.0;
    if timing {
        // Re-render the SAME scene to separate one-off cost from per-frame cost. The first
        // render builds every pipeline, compiles every recompiled shader and uploads every
        // texture; a steady frame does none of that. Reporting only the cold number would
        // overstate the per-frame cost by orders of magnitude, and reporting only the warm
        // one would hide a startup hitch users would actually feel.
        // >>> DROP WHAT THE COLD RENDER AND THE POST-WINDOW FRAMES LEFT IN THE SPLIT.
        //
        // The counters are drained per frame INSIDE the shot window and nowhere else, so by
        // here they hold the COLD render - 823 ms, 153 pipeline builds, every one of them
        // inside `key`'s stopwatch - plus the handful of real frames after the window. Divided
        // by the 60 warm samples that made `key` read 10.19 ms on a render whose whole encode
        // is 1.53 ms, which is the 13.8x the instrument-disagreement check was firing on.
        let _ = vitaslop_platform::gpu::take_prepare_split();
        let mut warm: Vec<f64> = Vec::new();
        for _ in 0..WARM_RENDER_SAMPLES {
            let t = std::time::Instant::now();
            let _ = renderer.render_frame(&scenes, display.0, display.1, CLEAR);
            warm.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        report_frame_timing(
            &frame_ms,
            cold_render_ms,
            &warm,
            renderer.last_split(),
            &enc_total,
            prep_frames,
        );
        report_hiccups(&hiccups);
        // The GPU's own clock over the warm re-renders of the final frame, per pass.
        println!("gpu time: {}", renderer.take_gpu_time_report());
        // Where `prepare` went, averaged over the WINDOW's real frames. `encode` is most of a
        // render and `prepare` is most of `encode`; this is the line that says what in it.
        if !prep_total.is_empty() {
            println!("hiccups: {}", prep_total.line(prep_frames));
        }
        // ...and the same window with the BUILDING frames taken out, which is the one to rank
        // off. See the drain site for what a single building frame does to the mean.
        if !prep_steady.is_empty() {
            println!(
                "hiccups: STEADY ({} of {} window frames built no pipeline and uploaded no                  texture) {}",
                steady_frames,
                prep_frames,
                prep_steady.line(steady_frames)
            );
        }
    }
    std::fs::create_dir_all(&shot_dir).map_err(|e| format!("mkdir: {e}"))?;
    let path = shot_dir.join("desktop.png");
    // Panel size, whatever the guest declared - see the sampled-shot write above.
    let fb = fb.scaled_to(GAME_W, GAME_H);
    std::fs::write(&path, fb.to_png()).map_err(|e| format!("write png: {e}"))?;
    // Diagnostic (VITASLOP_SOFTWARE=1): also render the frame's FINAL scene through the
    // software rasterizer and write it beside the GPU shot. The two paths share the scene
    // but nothing else, so a defect present in both is upstream of rendering (geometry,
    // capture, uniforms) rather than a shading bug - and the software path is the one that
    // reports per-draw `DSTAT` coverage under VITASLOP_DRAW_STATS. It renders one scene, so
    // on a title that composites offscreen passes it shows the composite only.
    if std::env::var_os("VITASLOP_SOFTWARE").is_some() {
        let sw = vitaslop_runtime::render::render_scene(scenes.last().unwrap(), GAME_W, GAME_H, CLEAR);
        let sw_path = shot_dir.join("software.png");
        std::fs::write(&sw_path, sw.to_png()).map_err(|e| format!("write png: {e}"))?;
        println!("headless: wrote {}", sw_path.display());
    }
    let frames = guest.frames();
    let clock_s = guest.clock_us() as f64 / 1e6;
    if let Some(why) = guest.ended_by() {
        println!(
            "headless: the run ENDED BEFORE the frame target ({frames} of {target}): {why}. That is the guest stopping, not the target being met - a deadlock, a thread exiting or a round budget running out all land here."
        );
    }
    println!(
        "headless: reached frame {frames}, wrote {} (guest clock {clock_s:.1}s over {frames} displayed frames = {:.2} display periods each). THAT COUNT IS THE TITLE'S OWN VBLANK DIVISOR and should be a WHOLE number: 1.00 for a 60 fps title, 2.00 for a 30 fps one. A fraction, or one more period than the title's own limiter waits for, is game time no displayed frame accounted for - and since audio is billed in clock time, on a device that is what fills the audio ring and drops the excess.",
        path.display(),
        clock_s * 60.0 / frames.max(1) as f64,
    );
    print!("{}", guest.idle_attribution());
    print!("{}", guest.blocked_threads());
    // The CALL TABLE (`VITASLOP_CALL_TABLE=<from>-<to>`) was only ever printed by the browser's
    // panel, so a native run that armed it collected the rows and printed nothing.
    if vitaslop_runtime::call_table::spec().is_some() {
        println!("headless: CALL TABLE\n{}", vitaslop_runtime::call_table::report());
    }
    // AUDIO AGAINST THE CLOCK IT IS PACED ON. `sceAudioOutOutput` parks one grain of
    // VIRTUAL time, so this is 1.00 on a healthy path whatever the frame rate - and it stays
    // 1.00 when the CLOCK itself is wrong, which is why the period count above is the other
    // half of the pair. See `AudioState::produced_seconds`.
    let audio_s = guest.audio_produced_seconds();
    if audio_s > 0.0 && clock_s > 0.0 {
        println!(
            "headless: the guest produced {audio_s:.1}s of SOUND against {clock_s:.1}s of emulated clock ({:.2}x). Audio is billed in clock time, so this is 1.00 on a healthy path at any frame rate; it is the PERIODS-PER-FRAME figure above, not this one, that catches a clock running fast.",
            audio_s / clock_s,
        );
    }
    // The fuel accounting's own totals, next to the clock they price. A mean burn near the
    // preemption interval means most suspends really are full slices; a mean far below it
    // with a huge total means the clock is being driven by the NUMBER of suspends, which is
    // the thing charging per unit of fuel exists to stop. A max above the interval is not a
    // busy title, it is a broken reading - the engine preempts at the interval.
    let (fuel, samples, max) = guest.fuel_report();
    if samples > 0 {
        println!(
            "headless: fuel {fuel} over {samples} suspends (mean {}, max {max}, interval {})",
            fuel.checked_div(samples).unwrap_or(0),
            vitaslop_runtime::host::QUANTUM_FUEL,
        );
    }
    // >>> THE HOST-DECODER DELIVERY DIGEST, next to the fuel it can move.
    //
    // `numOfOutput` is drained from a HOST DECODER THREAD, so the count the guest is handed on
    // any one call depends on how far that thread got in wall time - and the guest branches on
    // it. Two runs of one input script that disagree here have been told two different stories, and
    // the fuel total above is then expected to differ for that reason and not for a change
    // under test. It is the cheap first check on any two-run comparison of this title, because
    // it disagrees the FIRST time the race resolves differently rather than only when the
    // difference happens to survive to the end.
    let (au, pics, calls, _) = vitaslop_runtime::vita::avcdec::movie_counters();
    if calls > 0 {
        println!(
            "headless: movie delivery digest {:#018x} over {calls} calls ({au} access units, {pics} pictures). TWO RUNS OF ONE INPUT MUST AGREE ON THIS.",
            vitaslop_runtime::vita::avcdec::delivery_digest(),
        );
    }
    // The movie's SOUND path, whether or not the title ever closed the file: a title that
    // keeps its intro open for an attract loop never reaches `sceMp4CloseFile`, and that is
    // the only other place this line is printed on the desktop.
    if let Some(line) = vitaslop_runtime::vita::video::movie_audio_report() {
        println!("headless: {line}");
    }
    // The emitted work counter against wasmtime's own metering, over the same intervals.
    // Both engines preempt on that counter and the game clock is billed from it, and
    // nothing in a BROWSER run can say whether it agrees with a real engine - this is
    // where that is checked. It reads a little under 1.00 by construction: wasmtime bills
    // the counter's own operators, which the counter does not bill itself.
    // Code found at run time, totalled: the status line only prints at powers of two.
    let rt = guest.runtime_stats();
    if rt.entries > 0 {
        println!(
            "headless: runtime code: {} entries ({} swept) in {} side module(s), {} us translating",
            rt.entries, rt.swept, rt.modules, rt.busy_us
        );
    }
    if let Some((sw, wt, n)) = vitaslop_native::threaded::software_fuel_report() {
        println!(
            "headless: software fuel {sw} vs wasmtime {wt} over {n} samples (ratio {:.2}x)",
            sw as f64 / wt.max(1) as f64,
        );
    }
    // >>> WHICH GUEST INSTRUCTION MAKES THE HOST CALLS, when the profiler is armed.
    //
    // A phase that spends its frame in host calls says so in the per-NID tally, and the tally
    // then says nothing about WHERE - a title's lock traffic is thousands of calls to one NID
    // from a handful of call sites, and only the site names the loop to fix
    // [[vitaslop-rank-the-loop-not-the-nid]]. `VITASLOP_DBG_CALLSITES=1` keys the count by
    // (NID, guest return address); this is what prints it at the end of a headless run, which
    // is the only place a playbook-pinned window can be read off.
    if vitaslop_runtime::vita::callsite_profiling_on() {
        vitaslop_runtime::vita::dump_call_sites(400);
    }
    // ...and how long each of those sleeps ASKED for, which is what decides how many of them
    // a polling thread makes. See `vitaslop_runtime::vita::threadmgr::delay_census`.
    vitaslop_runtime::vita::threadmgr::dump_delay_census(30);
    // Zero unless the engine suspended a fiber without running any of our code, which on
    // a build with the emitted work check should be impossible.
    let stray = vitaslop_native::threaded::unattributed_suspends();
    if stray != 0 {
        println!("headless: {stray} suspends were not produced by the emitted work check");
    }
    // A playbook that failed fails the run, after everything above has been written out.
    if let Some(msg) = play_failed {
        return Err(format!("playbook: {msg}"));
    }
    Ok(())
}

/// Run the retail title in `dir` in a live window until the window closes or the guest
/// exits. Blocks until the event loop ends.
pub fn run(
    dir: PathBuf,
    save_dir: Option<PathBuf>,
    addons: Option<PathBuf>,
    repatch: Option<PathBuf>,
    apps: Vec<InstalledApp>,
) -> Result<(), String> {
    let input: SharedInput = Arc::new(Mutex::new(DesktopInput::default()));
    let mut guest = RetailGuest::new_with_exec(&dir, input.clone(), None, repatch.as_deref())?;
    if let Some(root) = addons.as_deref() {
        guest.mount_addons(root)?;
    }
    if let Some(root) = save_dir.as_deref() {
        guest.persist_to(root, &dir)?;
    }
    guest.install_apps(&apps)?;
    println!("loaded {} (decrypt + link + transpile {:.0} ms)", dir.display(), guest.build_ms);
    println!("controls: the default keyboard map (see the shell's settings); a gamepad also works; Space pauses, Esc quits");

    let pause_on_blur = vitaslop_runtime::knobs::var("VITASLOP_PAUSE_ON_BLUR").map(|v| v.trim() != "0").unwrap_or(true);
    let settings = vitaslop_frontend::settings::Settings::default();
    let event_loop = EventLoop::new().map_err(|e| format!("create event loop: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    // `VITASLOP_WINDOW_FRAMES=<n>`: close the window once the guest reaches frame n - a
    // window run that ends by itself, so its exit report can be read.
    let exit_at = std::env::var("VITASLOP_WINDOW_FRAMES").ok().and_then(|v| v.trim().parse::<u64>().ok());
    let mut app = RetailApp {
        session: Session::new(guest, input.clone(), Input::new(&settings), pause_on_blur),
        boot: Boot { dir, save_dir, addons, repatch, apps, input, pause_on_blur },
        window: None,
        gfx: None,
        exit_at,
        shot_every: shot_every(),
        shot_last: 0,
        final_shot: std::env::var("VITASLOP_WINDOW_SHOT").ok().map(std::path::PathBuf::from),
        final_requested: false,
        split: [0.0; 4],
        presented: None,
        force_present: true,
        perf_from: None,
    };
    let ended = event_loop.run_app(&mut app);
    app.session.guest.flush_save(true);
    app.session.report_audio();
    let [n, tick, present, presents] = app.split;
    if n > 0.0 {
        println!(
            "window thread: {n:.0} redraws, tick {:.2} ms + present {:.2} ms per redraw",
            tick / n,
            present / n
        );
    }
    if let (Some(g), true) = (app.gfx.as_ref(), presents > 0.0) {
        let [acq, enc, sub, wb] = g.timing.map(|t| t / presents);
        println!(
            "window presents: {presents:.0}, per present acquire {acq:.2} + encode {enc:.2} + submit {sub:.2} + write-back {wb:.2} ms"
        );
        let [n, wait, work] = *g.completions.lock().unwrap_or_else(|e| e.into_inner());
        println!(
            "guest completions: {n:.0} ({:.2} per present), {wait:.0} ms waiting for the renderer + {work:.0} ms rendering",
            n / presents
        );
    }
    if let Some(r) = app.session.guest.smp_report() {
        println!("{r}");
        println!("late present: the guest ran {} frame(s) on through slow presents", app.session.guest.late_opened());
    }
    // `VITASLOP_PERF` + `VITASLOP_PERF_FROM=<frame>`: where the guest's time went from that frame
    // to the exit - the runtime's phase table and the host calls, per guest frame.
    if let Some((from, t0)) = app.perf_from.filter(|_| vitaslop_runtime::perf::enabled()) {
        let frames = app.session.guest.frames().saturating_sub(from).max(1) as f64;
        println!("perf: {frames:.0} frames over {:.1} s of wall from frame {from}", t0.elapsed().as_secs_f64());
        for row in vitaslop_runtime::perf::table() {
            println!("perf phase: {row}");
        }
        println!(
            "perf dirty epoch: {} wraps, {} rebases (a wrap drops every texture's proof of being untouched)",
            vitaslop_runtime::perf::epoch_wraps(),
            vitaslop_runtime::perf::epoch_rebases()
        );
        for row in app.session.guest.host_call_report(20, frames) {
            println!("perf {row}");
        }
    }
    // `VITASLOP_WINDOW_SHOT=<png>`: the exit frame as the window SHOWED it - read off the surface
    // at its present (see `RetailApp::final_shot`). Only where the surface cannot be copied is it
    // re-rendered offscreen instead, and that is NOT the window's picture: a frame re-rendered on
    // its own lacks targets earlier frames baked - MEASURED, a fighting title's fights came
    // out HUD over black that way while the window drew them whole.
    if let (Ok(path), Some(g)) = (std::env::var("VITASLOP_WINDOW_SHOT"), app.gfx.as_ref()) {
        if std::path::Path::new(&path).exists() {
            println!("window shot: frame {} -> {path}", app.session.guest.frames());
        } else {
            let (scenes, display, presents) = app.session.scenes();
            let fb = g.snapshot(scenes, display, presents);
            let path = path.replace(".png", "-offscreen.png");
            match std::fs::write(&path, fb.to_png()) {
                Ok(()) => println!("window shot (offscreen re-render - see above): frame {} -> {path}", app.session.guest.frames()),
                Err(e) => eprintln!("window shot: could not write {path}: {e}"),
            }
        }
    }
    ended.map_err(|e| format!("run event loop: {e}"))?;
    Ok(())
}

/// The `--game` window: a session, presented straight to the surface, with the
/// statistics in the title bar.
struct RetailApp {
    session: Session,
    /// How this title was booted - what an exec (`Session::take_exec`) boots again with.
    boot: Boot,
    window: Option<Arc<Window>>,
    gfx: Option<RetailGfx>,
    exit_at: Option<u64>,
    /// `VITASLOP_WINDOW_SHOT_EVERY` - see [`shot_every`].
    shot_every: Option<(u64, std::path::PathBuf)>,
    shot_last: u64,
    /// `VITASLOP_WINDOW_SHOT`: the exit frame, captured off the surface at its present (the
    /// run exits on the redraw after), and whether that capture has been asked for.
    final_shot: Option<std::path::PathBuf>,
    final_requested: bool,
    /// The window thread's time per redraw, summed: `[redraws, tick ms, present ms]` - the
    /// tick is input + the guest step (its wait for the frame), the present is the encode,
    /// submit and render-target write-back. On the overlapped parallel engine the guest may
    /// run only one frame ahead of this thread, so a slow present is a slow guest.
    split: [f64; 4],
    /// The guest frame last presented, and whether the next redraw must present anyway (a
    /// resize). See [`RetailApp::about_to_wait`].
    presented: Option<u64>,
    force_present: bool,
    /// The frame (and the moment) the profilers were reset at - see `VITASLOP_PERF_FROM`.
    perf_from: Option<(u64, Instant)>,
}

/// `VITASLOP_PERF_FROM=<frame>`: reset the profilers when the guest reaches this frame, so the
/// exit report covers gameplay and not the boot. 0 (the default) measures the whole run.
fn perf_from_frame() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("VITASLOP_PERF_FROM").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `VITASLOP_WINDOW_SHOT_FROM=<frame>`: the periodic shots start at this frame - a dense
/// sequence around one moment without paying a surface readback on every frame before it.
fn shot_from() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("VITASLOP_WINDOW_SHOT_FROM").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// What a `--game` window booted its title from.
struct Boot {
    dir: PathBuf,
    save_dir: Option<PathBuf>,
    addons: Option<PathBuf>,
    repatch: Option<PathBuf>,
    apps: Vec<InstalledApp>,
    input: SharedInput,
    pause_on_blur: bool,
}

impl RetailApp {
    /// The guest replaced its own process (`sceAppMgrLoadExec`): boot that executable in its
    /// place, with the same input and saves - the headless run's rule. The window waits
    /// for the build (a compile-cache hit after the first time).
    fn follow_exec(&mut self, path: &str) -> Result<(), String> {
        println!("frame {}: the title exec'd {path} - booting it", self.session.guest.frames());
        self.reboot(Some(path), "")
    }

    /// The guest started another installed title (see [`RetailGuest::take_launch`]): that one
    /// takes this window over. The add-ons and overlay of the command line were the first's.
    fn follow_launch(&mut self, launch: &vitaslop_runtime::vita::shell::LaunchRequest) -> Result<(), String> {
        println!("frame {}: launched {} - booting it", self.session.guest.frames(), launch.title_id);
        self.boot.dir = launched_dir(&self.boot.apps, &launch.title_id)?;
        (self.boot.addons, self.boot.repatch) = (None, None);
        self.reboot(None, &launch.param)
    }

    /// Replace the running guest with the title [`Boot`] names, or with one of its executables.
    fn reboot(&mut self, exec: Option<&str>, app_param: &str) -> Result<(), String> {
        self.session.guest.flush_save(true);
        let b = &self.boot;
        let mut guest = RetailGuest::new_with_exec(&b.dir, b.input.clone(), exec, b.repatch.as_deref())?;
        guest.set_app_param(app_param);
        guest.install_apps(&b.apps)?;
        if let Some(root) = b.addons.as_deref() {
            guest.mount_addons(root)?;
        }
        if let Some(root) = b.save_dir.as_deref() {
            guest.persist_to(root, &b.dir)?;
        }
        if let Some(g) = self.gfx.as_ref() {
            guest.install_complete_scene_hook(g.completion_hook());
        }
        let settings = vitaslop_frontend::settings::Settings::default();
        self.session = Session::new(guest, b.input.clone(), Input::new(&settings), b.pause_on_blur);
        self.shot_last = 0;
        self.presented = None;
        Ok(())
    }
}

/// `VITASLOP_WINDOW_SHOT_EVERY=<n>`: also save the frame every `n` guest frames, through the
/// window's own renderer, as `f<frame>.png` in the directory of `VITASLOP_WINDOW_SHOT` - a
/// scripted window run's picture sequence, for runs nobody watches.
fn shot_every() -> Option<(u64, std::path::PathBuf)> {
    let n: u64 = std::env::var("VITASLOP_WINDOW_SHOT_EVERY").ok()?.trim().parse().ok().filter(|&n| n > 0)?;
    let shot = std::path::PathBuf::from(std::env::var("VITASLOP_WINDOW_SHOT").ok()?);
    Some((n, shot.parent().map(|p| p.to_path_buf()).unwrap_or_default()))
}

/// `VITASLOP_WINDOW_SIZE=<w>x<h>`: open a window (the `--game` window or the library shell) at
/// another size - a run sees the SCALED present a resized window does rather than the 1:1 one,
/// and a shot rig sees a whole page.
pub(crate) fn window_size_knob() -> Option<(u32, u32)> {
    let v = std::env::var("VITASLOP_WINDOW_SIZE").ok()?;
    let (w, h) = v.split_once('x')?;
    Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
}

impl ApplicationHandler for RetailApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let (w, h) = window_size_knob().unwrap_or((GAME_W, GAME_H));
        let attrs = crate::icon::with_icon(Window::default_attributes()).with_title("vitaslop").with_inner_size(LogicalSize::new(w, h));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        match RetailGfx::new(window.clone()) {
            Ok(g) => {
                println!("presenting on GPU: {}", g.adapter_name);
                self.session.guest.install_complete_scene_hook(g.completion_hook());
                self.gfx = Some(g);
            }
            Err(e) => {
                eprintln!("failed to init GPU surface: {e}");
                event_loop.exit();
                return;
            }
        }
        self.session.last_tick = Instant::now();
        self.window = Some(window);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let size = self.window.as_ref().map(|w| {
            let s = w.inner_size();
            (s.width.max(1) as f64, s.height.max(1) as f64)
        });
        match &event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(g) = self.gfx.as_mut() {
                    g.resize(size.width, size.height);
                }
                self.force_present = true;
            }
            WindowEvent::KeyboardInput { event: k, .. } => {
                let pressed = k.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = k.physical_key {
                    match code {
                        // Escape is the game's while its on-screen keyboard is open (it closes it).
                        KeyCode::Escape if pressed && !self.session.guest.ime_open() => {
                            event_loop.exit();
                            return;
                        }
                        KeyCode::Space if pressed && !k.repeat => self.session.paused = !self.session.paused,
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let t_tick = Instant::now();
                self.session.tick(size);
                if self.perf_from.is_none() && self.session.guest.frames() >= perf_from_frame() {
                    vitaslop_runtime::perf::reset();
                    vitaslop_native::perf::reset();
                    self.perf_from = Some((self.session.guest.frames(), Instant::now()));
                }
                self.split[0] += 1.0;
                self.split[1] += t_tick.elapsed().as_secs_f64() * 1000.0;
                if let Some(path) = self.session.take_exec()
                    && let Err(e) = self.follow_exec(&path)
                {
                    eprintln!("error: booting the exec'd {path}: {e}");
                    event_loop.exit();
                    return;
                }
                if let Some(l) = self.session.guest.take_launch()
                    && let Err(e) = self.follow_launch(&l)
                {
                    eprintln!("error: booting the launched {}: {e}", l.title_id);
                    event_loop.exit();
                    return;
                }
                let f = self.session.guest.frames();
                if let (Some((n, dir)), Some(g)) = (self.shot_every.as_ref(), self.gfx.as_mut())
                    && f / n > self.shot_last / n
                    && f >= shot_from()
                {
                    self.shot_last = f;
                    // `VITASLOP_FRAME_CAPSULE`: the frame this shot shows, for `frame-replay` - the
                    // window reaches frames a headless run's timing does not.
                    {
                        let (scenes, display, _) = self.session.scenes();
                        vitaslop_runtime::capsule::maybe_write_frame(scenes, display.0, display.1, CLEAR, f);
                    }
                    // The window's own pixels, read off the surface at this frame's present.
                    if !g.request_capture(dir.join(format!("f{f:06}.png"))) {
                        let (scenes, display, presents) = self.session.scenes();
                        if !scenes.is_empty() {
                            let fb = g.snapshot(scenes, display, presents);
                            let _ = std::fs::write(dir.join(format!("f{f:06}-offscreen.png")), fb.to_png());
                        }
                    }
                }
                if self.exit_at.is_some_and(|n| f >= n) {
                    // The exit frame's own pixels first: asked for here, written by this redraw's
                    // present, and the run ends on the next redraw.
                    let capture_now = !self.final_requested
                        && match (self.final_shot.clone(), self.gfx.as_mut()) {
                            (Some(path), Some(g)) => g.request_capture(path),
                            _ => false,
                        };
                    self.final_requested = true;
                    if !capture_now {
                        event_loop.exit();
                        return;
                    }
                }
                if let Some(gfx) = self.gfx.as_mut() {
                    // >>> A FRAME IS PRESENTED ONCE. Re-rendering an unchanged frame every display
                    // period cost a whole chain encode per redraw and, the guest running only one
                    // frame ahead of this thread, held the guest back by it - MEASURED (an action title):
                    // 16.26 ms of present per redraw, game clock 80% of the wall.
                    let frame_now = self.session.guest.frames();
                    // A NEW guest frame is encoded; a forced or paused present only re-scales the
                    // stage (see `RetailGfx::frame` for what re-encoding did to a feedback effect).
                    let new_frame = self.presented != Some(frame_now);
                    let fresh = self.force_present || new_frame || !self.session.live();
                    // What the guest did WHILE this thread presents: the sound it made, the game
                    // time it moved, and how long the speakers went dry. Named on a slow present.
                    let underrun = |s: &Session| s.audio.as_ref().map_or(0.0, |a| a.stats().underrun_s);
                    let around0 = (self.session.guest.audio_produced_seconds(), self.session.guest.clock_us(), underrun(&self.session));
                    let late = self.session.guest.late_handle();
                    let (scenes, display, presents) = self.session.scenes();
                    if fresh && !scenes.is_empty() {
                        self.presented = Some(frame_now);
                        self.force_present = false;
                        let t_present = Instant::now();
                        let build0 = vitaslop_platform::gpu::peek_pipeline_build_split();
                        if let Some(l) = &late {
                            l.begin();
                        }
                        let presented = gfx.present(scenes, display, presents, new_frame);
                        if let Some(l) = &late {
                            l.end();
                        }
                        // The write-backs PAUSE the parallel guest, so they wait for every worker
                        // to reach a switch point - a long host call holds them up. Timed apart.
                        let t_wb = Instant::now();
                        if let Ok(wb) = &presented {
                            self.session.apply_writebacks(wb);
                        }
                        let writeback_ms = t_wb.elapsed().as_secs_f64() * 1000.0;
                        let present_ms = t_present.elapsed().as_secs_f64() * 1000.0;
                        self.split[2] += present_ms;
                        self.split[3] += 1.0;
                        // A present long enough to starve the sound is named with its frame: the
                        // run line's per-present average cannot say WHERE a hitch was.
                        if present_ms > 30.0 {
                            // Of it, the shader work: our translation, the driver's module and
                            // pipeline compiles - which half a fix would have to move.
                            let b = vitaslop_platform::gpu::peek_pipeline_build_split();
                            let around1 = (self.session.guest.audio_produced_seconds(), self.session.guest.clock_us(), underrun(&self.session));
                            tracing::info!(
                                target: "vitaslop::status",
                                frame = frame_now,
                                ms = present_ms as u64,
                                translate_ms = (b.0 - build0.0) as u64,
                                module_ms = (b.1 - build0.1) as u64,
                                pipeline_ms = (b.2 - build0.2) as u64,
                                writeback_ms = writeback_ms as u64,
                                sound_made_ms = ((around1.0 - around0.0) * 1000.0) as u64,
                                game_ms = around1.1.saturating_sub(around0.1) / 1000,
                                dry_ms = ((around1.2 - around0.2) * 1000.0) as u64,
                                "slow window present"
                            );
                        }
                        match presented {
                            Ok(_) => {}
                            Err(e) => {
                                eprintln!("error: {e}");
                                event_loop.exit();
                                return;
                            }
                        }
                    }
                }
                if let (Some(stats), Some(w)) = (self.session.stats(Instant::now()), self.window.as_ref()) {
                    w.set_title(&format!("vitaslop  |  {}", stats.title_line()));
                }
                return;
            }
            _ => {}
        }
        self.session.event(&event, size);
    }

    /// While the guest steps, SLEEP until its next frame is due rather than redraw at once: a
    /// redraw with nothing new to show is skipped anyway (see the present above).
    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let due = if self.session.live() && !self.force_present { self.session.due_in() } else { Duration::ZERO };
        if due > Duration::from_millis(1) {
            event_loop.set_control_flow(ControlFlow::WaitUntil(Instant::now() + due));
        } else {
            event_loop.set_control_flow(ControlFlow::Poll);
            if let Some(w) = self.window.as_ref() {
                w.request_redraw();
            }
        }
    }
}

