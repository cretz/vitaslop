//! Vita host-call implementations, grouped by module (one file per Sce* module,
//! mirroring the vita-headers layout). Each module holds the handler bodies; the
//! single [`dispatch`] match below routes a function NID straight to its handler.

pub mod at9;
pub mod audio;
pub mod audiodec;
pub mod audioin;
pub mod avcdec;
pub mod avplayer;
pub mod camera;
pub mod cfmt;
pub mod ctrl;
pub mod dbg;
pub mod display;
pub mod fiber;
pub mod fios2;
pub mod gesture;
pub mod gxm;
pub mod gxmctx;
pub mod gxmprog;
pub mod gxmstate;
pub mod hevag;
pub mod http;
pub mod ime;
pub mod iofilemgr;
pub mod jpeg;
pub mod jpegenc;
pub mod kmutex;
pub mod libkernel;
pub mod livearea;
pub mod location;
pub mod lwsync;
pub mod lwwork;
pub mod mirror;
pub mod net;
pub mod ngs;
pub mod np;
pub mod pgf;
pub mod processmgr;
pub mod pvf;
pub mod sce_xml;
pub mod services;
pub mod shell;
pub mod sync;
pub mod sysmem;
pub mod threadmgr;
pub mod touch;
pub mod video;
pub mod voice;

use crate::host::{GuestCtx, HttpSwitch, VitaState};
use crate::nid::{
    atomic as at_nid, audio as audio_nid, audiodec as ad_nid, audioin as audioin_nid,
    avplayer as avp_nid, ctrl as ctrl_nid, dbg as dbg_nid, display as display_nid,
    fiber as fiber_nid, fios2 as fios2_nid, gxm as gxm_nid, http as http_nid, ime as ime_nid,
    iofilemgr as io_nid, libkernel as lk_nid, livearea as livearea_nid, lwsync as lw_nid,
    net as net_nid, ngs as ngs_nid, np as np_nid, np_party as party_nid, pgf as pgf_nid,
    processmgr as pm_nid, pvf as pvf_nid, rudp as rudp_nid, services as sv_nid, sync as sync_nid,
    sysmem as sm_nid, threadmgr as tm_nid, videodec as vd_nid, voice as voice_nid, xml as xml_nid,
};
use crate::{SvcOutcome, nid};

use std::collections::BTreeMap;
use std::sync::{LazyLock, Mutex};

/// The inline form of host import `func_nid` - the code the transpiler emits straight
/// into the guest instead of trapping to the host - or `None` for every NID with real
/// behaviour, which is nearly all of them.
///
/// The one place that decides what may be inlined, because only this crate knows what
/// a NID means. Three shapes qualify and no others:
/// - a pure read through a guest pointer (the GXM reflection getters);
/// - a read of a host value that cannot change while guest code runs (the mirror block -
///   see [`mirror`]);
/// - a read-modify-write of state the guest OWNS, whose contended cases still reach the
///   host. That is the GXM context setters ([`gxmctx`]) and the uncontended half of a
///   lightweight mutex ([`lwwork`]), and the second one is only admissible because on the
///   device that half is userspace too;
/// - a BULK move or compare over guest memory and nothing else (the `sceClibMem*` trio in
///   [`libkernel`]), which is the first shape whose reach the guest chooses rather than the
///   emitter, and so the first whose guard is arithmetic rather than a constant.
/// Whether the module about to be linked will run under the PREEMPTIVE scheduler.
///
/// The HOST MIRROR block only exists under that scheduler - it is refreshed at its single
/// resume point - and one mirrored value, the RTC wall tick, is a pure function of the virtual
/// clock only there ([`crate::vita::mirror::SLOT_RTC_LO`] states the contract). The linker runs
/// BEFORE any `VitaState` exists, so the answer cannot be read off one; a frontend that stands
/// up the threaded scheduler says so here first.
///
/// Defaults to FALSE, which is the safe direction: an entry point that forgets to set it loses
/// an optimisation, where the other default would serve a clock the contract does not cover.
static PREEMPTIVE_LINK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Declare that the next [`link`](crate::link::link) is for a preemptive run. See
/// [`PREEMPTIVE_LINK`].
pub fn set_preemptive_linking(on: bool) {
    PREEMPTIVE_LINK.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the module about to be linked will run its guest threads AT ONCE on several
/// workers (the browser's `VITASLOP_SMP=1`). Off by default, like [`PREEMPTIVE_LINK`] and for
/// the same reason: the linker runs before any `VitaState` exists.
static SMP_LINK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Declare that the next [`link`](crate::link::link) is for a PARALLEL run. See
/// [`smp_inline_filter`] for what that refuses.
pub fn set_smp_linking(on: bool) {
    SMP_LINK.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the next link is for a parallel run - see [`set_smp_linking`].
pub fn smp_linking() -> bool {
    SMP_LINK.load(std::sync::atomic::Ordering::Relaxed)
}

/// >>> WHICH INLINE FORMS SURVIVE PARALLEL GUEST EXECUTION, and what the rest become.
///
/// Every inline form was admitted under one of the argument shapes in [`inline_op`]'s doc, and
/// two of those shapes lean on ONE guest thread running at a time:
///
/// - the MIRROR block's contract is "cannot change while guest code runs". Under SMP a
///   refresh on one worker lands while another worker's thread is mid-slice. A single GLOBAL
///   word survives that - a vblank count or a constant is simply a newer value, as it is on
///   hardware - but a PER-THREAD slot does not (`CURRENT_THREAD`, `THREAD_ID`, the spin
///   budget, the yield flags: there is one block and several current threads), and a two-word
///   PAIR can tear (the clock's low word from one refresh, its high word from the next).
/// - the LOCK forms are check-then-store with no compare-and-swap, correct only because nothing
///   else can run between the check and the store.
///
/// So under SMP: plain global mirror reads stay; the vblank read keeps its value but loses its
/// parking budget (a spin then burns its worker until the fuel preempts it, which on a separate
/// core costs nobody else anything); every per-thread, paired or lock form is refused and runs
/// as the host call it always could have been - under the host mutex, which is what makes it
/// atomic with every other host call. The guest-owned read-modify-writes (GXM context setters,
/// the uniform ring, `sceClib` bulk ops) are untouched: on hardware those are plain userspace
/// code too, with exactly the races the guest itself has.
///
/// A NID whose handler needs the RUN worker's JavaScript (see
/// [`smp_owner_only`]) may not take the non-suspending trap either: the parallel scheduler can
/// only forward a call it is allowed to suspend.
/// `VITASLOP_SMP_LWMUTEX_INLINE` (default on): whether a parallel link inlines the lightweight
/// mutex as compare-and-swaps (`InlineOp::LwMutexSmp`) rather than refusing it.
fn smp_lwmutex_inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::knobs::var("VITASLOP_SMP_LWMUTEX_INLINE")
            .ok()
            .as_deref()
            != Some("0")
    })
}

fn smp_inline_filter(
    func_nid: u32,
    op: vitaslop_transpiler::InlineOp,
) -> Option<vitaslop_transpiler::InlineOp> {
    use vitaslop_transpiler::InlineOp as I;
    let global_slot = |s: u32| s == mirror::SLOT_VCOUNT || s == mirror::SLOT_SA_BANK;
    // The per-thread and paired forms have SMP spellings (see each `InlineOp`): the thread
    // words become instance globals, the clocks one atomic 64-bit word, the elided yield a test
    // of THIS worker's runnable count. Measured reason they are worth it: a football title's
    // loop threads poll `GetThreadId` / `GetProcessTimeWide` / `DelayThread(0)` ~16,000 times
    // a frame each, and as host calls that doubled the parallel run's frame (`smp25e`).
    let clock = |slot: u32| match slot {
        s if s == mirror::SLOT_CLOCK_LO => Some(false),
        s if s == mirror::SLOT_RTC_LO => Some(true),
        _ => None,
    };
    match op {
        I::LoadMirror { slot } if slot == mirror::SLOT_THREAD_ID => {
            Some(I::ThreadWord { cur: false })
        }
        I::LoadMirror { slot } if slot == mirror::SLOT_CURRENT_THREAD => {
            Some(I::ThreadWord { cur: true })
        }
        I::LoadMirror { slot } => global_slot(slot).then_some(op),
        I::LoadMirrorParking { slot, .. } => global_slot(slot).then_some(I::LoadMirror { slot }),
        I::LoadMirrorPair { slot } => clock(slot).map(|rtc| I::LoadClock64 { rtc }),
        I::StoreMirrorPair { slot } => clock(slot).map(|rtc| I::StoreClock64 { rtc }),
        I::DelayYield { cap, .. } => Some(I::SmpDelayYield { cap }),
        // The lightweight mutex has a compare-and-swap spelling (see `I::LwMutexSmp` and
        // `lwwork::CONTENDED`) - the device's own userspace take. `VITASLOP_SMP_LWMUTEX_INLINE=0`
        // is the arm back to the host call.
        I::LwMutexLock { layout, .. } if smp_lwmutex_inline() => {
            Some(I::LwMutexSmp { layout, lock: true })
        }
        I::LwMutexUnlock { layout, .. } if smp_lwmutex_inline() => Some(I::LwMutexSmp {
            layout,
            lock: false,
        }),
        I::LwMutexLock { .. }
        | I::LwMutexUnlock { .. }
        | I::KernelMutexLock { .. }
        | I::KernelMutexUnlock { .. } => None,
        I::Fast if smp_owner_only(func_nid) => None,
        other => {
            // Anything else that names a mirror slot is a form added after this filter was
            // written; refuse it until someone has made the argument above for it.
            if other.mirror_slot().is_some_and(|s| !global_slot(s)) {
                return None;
            }
            Some(other)
        }
    }
}

/// >>> THE HOST CALLS THAT MUST RUN ON THE WORKER THAT OWNS THE EMULATOR'S JAVASCRIPT.
///
/// Under the parallel browser scheduler a host call normally runs on the worker whose guest
/// thread made it, under the host mutex. These cannot: their handlers reach an object that
/// exists in ONE worker's JavaScript heap - a WebCodecs decoder (whose pictures also arrive on
/// that worker's event loop), the storage worker's synchronous reader, the page relay for
/// location. From anywhere else the handle names a different object, or none. So the calling
/// thread is suspended and the call is FORWARDED to the run worker, which dispatches it and
/// hands the registers back.
///
/// Chosen by LIBRARY rather than call by call: the whole family shares the backing object,
/// the calls are rare next to a frame's GXM traffic, and a family member left off would be a
/// wrong object rather than a slow call. The owning backends also check the worker they run on
/// and fail loudly, so a miss here is a panic that names itself, never silent corruption.
pub fn smp_owner_only(func_nid: u32) -> bool {
    smp_forwarded(func_nid, false)
}

/// [`smp_owner_only`] for a run that knows whether its guest workers each hold their own view
/// of the title's storage ring: when they do, the pure file families (`sceIo`, `sceFios`) run
/// where they are made. `VITASLOP_SMP_FORWARD` still wins - it is the bisection override.
///
/// MEASURED why (`tel25h`, a baseball title): with audio off the forward list, `sceIoPread` was the only
/// per-frame forward left, and each one parked its thread and held the idle clock for the
/// length of a present.
pub fn smp_forwarded(func_nid: u32, storage_on_workers: bool) -> bool {
    const FAMILIES: &[&str] = &[
        "sceIo",
        "sceFios",
        "sceAvcdec",
        "sceVideodec",
        "sceMp4",
        // The whole-movie player decodes through the same WebCodecs decoder the run worker
        // owns. MEASURED: an SMP guest worker's GetVideoData reached it and panicked.
        "sceAvPlayer",
        "sceAudiodec",
        // NOT sceAudioOut: its sink writes a SharedArrayBuffer ring through per-WORKER views
        // (`vitaslop_web::audio::install_ring`), so it runs on whichever worker calls it.
        // MEASURED forwarded (tel25f/g): it was the per-frame forward that parked a baseball and
        // a football title's audio threads behind every present.
        "sceAudioIn",
        "sceLocation",
        "sceAppUtil",
        "sceSaveData",
        "sceNpTrophy",
        "scePvf",
        "sceLiveArea",
        "scePlayer",
    ];
    let name = crate::nid::name(func_nid);
    // `VITASLOP_SMP_FORWARD=<prefix>[,<prefix>...]`: forward these too - the bisection knob for
    // a defect that appears when a family STOPS being forwarded.
    static EXTRA: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let extra = EXTRA.get_or_init(|| {
        crate::knobs::var("VITASLOP_SMP_FORWARD")
            .map(|v| {
                v.split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    });
    if extra.iter().any(|p| name.starts_with(p.as_str())) {
        return true;
    }
    // A family's COMMON DIALOG calls (`sceSaveDataDialog*`, `sceNpTrophySetupDialog*`) are the
    // dialog state machine in `services` - host state only, no file and no JavaScript - and a
    // title polls their status once a frame. Forwarded, each poll parked its thread until the
    // run worker's present was over (a football title: 62 of 158 forwards a window).
    if name.contains("Dialog") {
        return false;
    }
    // The system/app PARAMETER getters answer constants (`services::apputil_*_param_get_*`) -
    // no state, no file, no JavaScript - and a title may poll them every frame: MEASURED a fighting
    // title (`sw25r`) 96 forwards a window of `sceAppUtilSystemParamGetInt`.
    if name.starts_with("sceAppUtilSystemParam") || name.starts_with("sceAppUtilAppParam") {
        return false;
    }
    // The families whose ONLY JavaScript is the storage reader. The others that read files
    // (`sceAppUtil`, `sceSaveData`, `sceNpTrophy`, `scePvf`, `sceLiveArea`) stay forwarded:
    // they are rare, and not every call in them has been audited for other JS.
    if storage_on_workers && (name.starts_with("sceIo") || name.starts_with("sceFios")) {
        return false;
    }
    FAMILIES.iter().any(|f| name.starts_with(f))
}

/// The forwarded calls whose route is decided per CALL rather than per NID: the scheduler asks
/// [`crate::host::VitaEnv::smp_call_is_self_contained`] under the host lock, runs the call
/// locally when it says so, and forwards it otherwise.
///
/// `sceAudiodecDecode` serves two codecs under one NID: AT9 (pure Rust) and a movie's AAC (the
/// run worker's WebCodecs). MEASURED (`sw25r`): 200 AT9 decodes a window were forwarded,
/// each parking its audio thread until the run worker's present was over.
pub fn smp_forward_per_call(func_nid: u32) -> bool {
    matches!(func_nid, ad_nid::DECODE | ad_nid::DECODE_N_FRAMES)
}

pub fn inline_op(func_nid: u32) -> Option<vitaslop_transpiler::InlineOp> {
    let op = inline_op_one_baton(func_nid)?;
    if smp_linking() {
        return smp_inline_filter(func_nid, op);
    }
    Some(op)
}

/// [`inline_op`] as the one-baton scheduler has it - every form, under the arguments in the
/// module docs. [`smp_inline_filter`] narrows this for a parallel run.
fn inline_op_one_baton(func_nid: u32) -> Option<vitaslop_transpiler::InlineOp> {
    if no_inline_imports() {
        return None;
    }
    if func_nid == gxm_nid::SET_FRAGMENT_TEXTURE && no_inline_texture() {
        return None;
    }
    if no_inline_clib() && is_clib_bulk(func_nid) {
        return None;
    }
    if is_uniform_reserve(func_nid) && (no_inline_reserve() || uniform_poison()) {
        return None;
    }
    if func_nid == gxm_nid::SET_UNIFORM_DATA_F && (no_inline_uniform_data() || uniform_watch()) {
        return None;
    }
    gxm::inline_op(func_nid)
        .or_else(|| display::inline_op(func_nid))
        .or_else(|| libkernel::inline_op(func_nid))
        .or_else(|| {
            let preemptive = PREEMPTIVE_LINK.load(std::sync::atomic::Ordering::Relaxed);
            services::inline_op(func_nid, preemptive).or_else(|| {
                (!no_inline_mutex())
                    .then(|| sync::inline_op(func_nid, preemptive))
                    .flatten()
            })
        })
        .or_else(|| {
            (!no_inline_lwmutex())
                .then(|| lwsync::inline_op(func_nid))
                .flatten()
        })
        .or_else(|| {
            (!no_inline_delay())
                .then(|| threadmgr::inline_op(func_nid))
                .flatten()
        })
        .or_else(|| {
            (!no_inline_stubs())
                .then(|| stub_inline_op(func_nid))
                .flatten()
        })
}

/// `VITASLOP_NO_INLINE_DELAY`: route every `sceKernelDelayThread` through the host, leaving
/// every other inline form on. The scoped A/B arm for the elided-yield form
/// ([`vitaslop_transpiler::InlineOp::DelayYield`]), and the way to see every yield in the
/// host-call histogram again - an inlined one never reaches the host.
fn no_inline_delay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::flag("VITASLOP_NO_INLINE_DELAY"))
}

// The NIDs whose `dispatch` arm is exactly `cont!(..)`, DERIVED from the dispatch table
// itself by `build.rs`: `DISPATCH_CONT_ONLY`, `DISPATCH_CONT_ONLY_ARMS` and
// `dispatch_arm_is_cont_only`. See that script for why the set is generated, not written.
include!(concat!(env!("OUT_DIR"), "/dispatch_cont_only.rs"));

/// Host functions that never return to their guest caller: the handler always ends the run
/// (or the calling thread for good), so the instructions after a call to one are never reached
/// from it. The transpiler stops discovery there, as after a noreturn `svc`, instead of walking
/// the padding and literals behind the call as code. Kept to calls whose handler can ONLY stop:
/// `__stack_chk_fail` ([`libkernel::stack_chk_fail`]) is a fatal check by definition.
pub fn never_returns(func_nid: u32) -> bool {
    matches!(func_nid, lk_nid::STACK_CHK_FAIL)
}

/// Whether `func_nid`'s handler can only ever CONTINUE, so the transpiler may route the
/// call through the non-suspending trap ([`vitaslop_transpiler::abi::IMPORT_FAST_NAME`]).
///
/// # This list is DERIVED, not written
/// The admissibility test is the SHAPE of the dispatch arm: `cont!(handler(..))` in
/// [`dispatch`] is an unconditional `Continue` around a handler that returns NOTHING, so it
/// cannot block, reschedule, flip or exit whatever the guest passes it - a handler returning
/// `()` has no channel through which to ask for a suspension, because the `SvcOutcome` IS
/// that channel. `build.rs` reads that shape off `src/vita/mod.rs` and generates
/// `dispatch_arm_is_cont_only`, so the fast set and the dispatch table cannot disagree.
///
/// That closes the footgun the hand-written list documented and could not enforce: a handler
/// that grows a parking path has to start returning its own `SvcOutcome`, which takes its arm
/// out of the `cont!` shape, which takes it out of this set - one edit, mechanically. And it
/// closes the other direction, which cost more: the written list named 23 NIDs drawn from ONE
/// racing title's profile, while 684 arms (873 NIDs) qualify. On a device capture of a fighting title
/// 318 of 456 host calls a frame took the suspending path; nearly all of them are `cont!`
/// arms that no profile had ever put in front of anyone.
///
/// # What is NOT in the set, and why nothing has to be excluded by name
/// Every handler that can park returns its outcome, so the shape test already refuses it:
/// `sceGxmFinish` and `sceGxmNotificationWait` (a small target's completion parks the thread
/// there in the browser - `VitaState::complete_scene_async`), `sceGxmDisplayQueueAddEntry` and
/// `sceSharedFbEnd` (`Flip`), every wait (sema, cond, event flag, thread end, vblank,
/// framebuffer), `sceKernelDelayThread`, the thread and process exits, the blocking IO reads,
/// the fibers, and the audio/camera inputs. [`FAST_EXCLUDED`] exists for a handler that IS
/// `cont!` yet must not be fast anyway, and an entry there needs a named reason.
///
/// `sceGxmEndScene` is out for the same structural reason - its arm returns an `SvcOutcome` -
/// and it is worth saying why that is still right now that the arm happens to return
/// `Continue` on every path: the completion this area parks for has moved between EndScene
/// and the guest's own GPU wait twice, and the arm shape is where that choice is expressed.
///
/// The one scheduler path that does NOT go through `SvcOutcome` is `VitaState::pending_early`
/// (the browser drains it after a suspension). It is written in exactly one function,
/// `gxm::complete_scenes_through`, reached only from those same three handlers - so it cannot
/// be raised by anything the shape test admits. That is the whole argument for an empty
/// exclusion list, and it is the thing to re-check if a new handler ever sets that field.
///
/// # Preemption, which is the one thing a fast call cannot do
/// The fast trap cannot suspend, so a host-call quantum that expires on one only raises a flag
/// for the next suspending call. That is not the browser's only preemption mechanism and never
/// was: the transpiler emits a SOFTWARE FUEL counter on guest loop BACK EDGES, which is what
/// reaches a loop making no suspending call at all (see `browser_sched::preempt_note`). A spin
/// waiting on another thread still yields there.
///
/// # The A/B arms, and why the DEFAULT is still the old list
/// Three points from ONE build, chosen at run time:
/// - `VITASLOP_NO_FAST_IMPORT=1` - nothing is fast, every call takes the suspending trap;
/// - the default - the hand-written 23 ([`CURATED_FAST_NIDS`]), i.e. today's behaviour;
/// - `VITASLOP_FAST_IMPORT_CURATED=1` - the old hand-written 23 (the falsifier; derived is now the default).
///
/// The derived set is not the default YET, and that is deliberate: it is one of three
/// independent guest-CPU changes in flight, and they are being priced in ONE batch against a
/// SHARED baseline of today's defaults - on a machine whose control spread at the median is
/// 2.6 ms, three separate batches means three warm-ups and three control spreads for one
/// question. Flip the default here when that batch has priced it; the derivation, the tests
/// and the exclusion list do not change when it does.
pub fn fast_nid(func_nid: u32) -> bool {
    if no_fast_import() {
        return false;
    }
    // A parallel run forwards these to the run worker, which needs a suspension to do it.
    if smp_linking() && smp_owner_only(func_nid) {
        return false;
    }
    if fast_import_derived() {
        return fast_admissible(func_nid);
    }
    CURATED_FAST_NIDS.contains(&func_nid)
}

/// Whether the DERIVED rule admits `func_nid`: its dispatch arm is exactly `cont!(..)` and it
/// is not held back by name. Separate from [`fast_nid`] because the knob decides which SET is
/// in use and this decides what is IN the derived one - and the tests have to reach the second
/// question whatever the first is answering today.
fn fast_admissible(func_nid: u32) -> bool {
    dispatch_arm_is_cont_only(func_nid) && !FAST_EXCLUDED.iter().any(|(n, _)| *n == func_nid)
}

/// A NID whose dispatch arm IS `cont!(..)` and which must still not be routed through the
/// non-suspending trap, with the reason it is held back.
///
/// The parking handlers all return their own `SvcOutcome`, so the shape test refuses them
/// without help. What lands here is the kind the type system cannot see: a handler that
/// returns a plain value and can still leave its call unfinished - today, the SceMp4 arms that
/// call back into the title (`SvcOutcome::CallGuest` is decided by the dispatch wrapper, not
/// by the arm's shape). A reason in a list beats a reason in a commit message.
pub const FAST_EXCLUDED: &[(u32, &str)] = &[
    // SceMp4 reading a movie through the TITLE's own file functions calls back into the guest
    // mid-call (`SvcOutcome::CallGuest`, see `video::MovieSource::Guest`), and the browser runs
    // that on a nested JSPI stack the guest's stack has to suspend for. Every arm that can reach
    // a read - open (the header), the unit fetches, and the two teardowns (the title's close
    // and its allocator's free) - is `cont!` in shape and must still take the suspending trap.
    (
        sv_nid::MP4_OPEN_FILE,
        "can call the title's file functions (CallGuest)",
    ),
    (
        sv_nid::MP4_CLOSE_FILE,
        "can call the title's file functions (CallGuest)",
    ),
    (
        sv_nid::MP4_STOP_FILE_STREAMING_C05DFF01,
        "can call the title's file functions (CallGuest)",
    ),
    (
        sv_nid::MP4_GET_NEXT_UNIT_8BE0E3D3,
        "can call the title's file functions (CallGuest)",
    ),
    (
        sv_nid::MP4_GET_STREAM_INFO,
        "can call the title's file functions (CallGuest)",
    ),
    // SceAvPlayer calls back into the title from EVERY arm: the event callback (a STOP at the
    // movie's natural end is delivered from whichever call notices it), the frame allocator,
    // and the title's own file functions for the source (`avplayer::deliver` and friends).
    // MEASURED: a title's intro movie aborted the browser run at its first call after
    // AddSource - "routed through the NON-SUSPENDING trap but its handler returned CallGuest".
    (
        avp_nid::INIT,
        "calls the title's allocator / event callback (CallGuest)",
    ),
    (
        avp_nid::ADD_SOURCE,
        "calls the title's file functions (CallGuest)",
    ),
    (
        avp_nid::START,
        "delivers events to the title's callback (CallGuest)",
    ),
    (
        avp_nid::STOP,
        "delivers events to the title's callback (CallGuest)",
    ),
    (
        avp_nid::PAUSE,
        "delivers events to the title's callback (CallGuest)",
    ),
    (
        avp_nid::RESUME,
        "delivers events to the title's callback (CallGuest)",
    ),
    (
        avp_nid::CLOSE,
        "calls the title's free / file close (CallGuest)",
    ),
    (
        avp_nid::IS_ACTIVE,
        "can deliver the natural-end STOP event (CallGuest)",
    ),
    (
        avp_nid::CURRENT_TIME,
        "can deliver the natural-end STOP event (CallGuest)",
    ),
    (
        avp_nid::JUMP_TO_TIME,
        "reads through the title's file functions (CallGuest)",
    ),
    (
        avp_nid::SET_LOOPING,
        "can deliver the natural-end STOP event (CallGuest)",
    ),
    (
        avp_nid::STREAM_COUNT,
        "can deliver the natural-end STOP event (CallGuest)",
    ),
    (
        avp_nid::GET_STREAM_INFO,
        "can deliver the natural-end STOP event (CallGuest)",
    ),
    (
        avp_nid::ENABLE_STREAM,
        "can deliver the natural-end STOP event (CallGuest)",
    ),
    (
        avp_nid::DISABLE_STREAM,
        "can deliver the natural-end STOP event (CallGuest)",
    ),
    (
        avp_nid::GET_VIDEO_DATA,
        "allocates frames / reads through the title (CallGuest)",
    ),
    (
        avp_nid::GET_AUDIO_DATA,
        "reads through the title's file functions (CallGuest)",
    ),
];

/// The hand-written fast list as it stood before the set was derived, and still the DEFAULT
/// until the derived set is priced - it is the middle point of the A/B, so one build can hold
/// "today's 23" against "all-slow" and "derived" without a second binary in the comparison.
///
/// `the_curated_list_is_a_subset_of_the_derived_one` holds it to the derivation: every name
/// here must still be admitted by the shape test, so this cannot quietly become a second,
/// divergent opinion about what may suspend.
pub const CURATED_FAST_NIDS: &[u32] = &[
    gxm_nid::DRAW,
    gxm_nid::DRAW_PRECOMPUTED,
    gxm_nid::BEGIN_SCENE,
    gxm_nid::SET_VISIBILITY_BUFFER,
    gxm_nid::COLOR_SURFACE_GET_DATA,
    gxm_nid::COLOR_SURFACE_GET_STRIDE_IN_PIXELS,
    gxm_nid::PAD_HEARTBEAT,
    lw_nid::SIGNAL_LW_COND,
    lw_nid::TRY_LOCK_LW_MUTEX,
    sync_nid::UNLOCK_MUTEX,
    sync_nid::SIGNAL_COND,
    lk_nid::CLIB_MSPACE_MALLOC,
    lk_nid::CLIB_MSPACE_MEMALIGN,
    lk_nid::CLIB_MSPACE_FREE,
    lk_nid::GET_TLS_ADDR,
    ngs_nid::VOICE_GET_STATE_DATA,
    ngs_nid::SYSTEM_UPDATE,
    ngs_nid::VOICE_SET_PARAMS_BLOCK,
    pm_nid::POWER_TICK,
    sv_nid::APP_MGR_GET_APP_STATE,
    sv_nid::SYSTEM_GESTURE_UPDATE_TOUCH_RECOGNIZER,
    sv_nid::SYSTEM_GESTURE_GET_TOUCH_EVENTS_COUNT,
    sv_nid::TOUCH_READ,
];

/// Whether to use the DERIVED fast set - every `cont!` dispatch arm, 873 NIDs over 684 arms -
/// rather than the 23 hand-picked ones. **DERIVED IS THE DEFAULT**;
/// `VITASLOP_FAST_IMPORT_CURATED=1` is the falsifier that restores the hand-written list.
/// Read at LINK time, so it must be set for the whole run.
///
/// # Why the default moved, and what it rests on
/// The old list was hand-written from ONE racing title's host-call profile, so every other
/// title paid a JSPI stack switch on calls that provably cannot suspend. The derivation is
/// not a judgement: a handler that returns `()` has no channel through which to ask for a
/// suspension, because `SvcOutcome` IS that channel - so `cont!(handler(..))` is the whole
/// admissibility test, and a handler that later grows a parking path must start returning an
/// outcome, which takes its arm out of the shape and out of the set in the same edit.
///
/// MEASURED, desktop browser, a fighting title, seven sampled frames per arm: the share of
/// host calls taking the NON-SUSPENDING trap goes from a median of ~21% to ~45%, with six of
/// the seven derived samples above the curated median. The frames are not paired, so that is
/// a direction and a magnitude rather than a precise figure - but the mechanism is not in
/// doubt (a suspending call is a stack switch; a fast one is a direct call), and the picture
/// is unchanged: 72 of 72 shots bit-identical across three titles, one build, a knob per arm.
/// The wall-clock effect is UNMEASURED - this rig's browser timing could not resolve effects
/// of this size - so do not quote a millisecond figure for it.
fn fast_import_derived() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::knobs::flag("VITASLOP_FAST_IMPORT_CURATED"))
}

fn no_fast_import() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::flag("VITASLOP_NO_FAST_IMPORT"))
}

/// The calls whose handler is EXACTLY `ctx.ret(0)` - a constant return and nothing else -
/// so the transpiler can emit the constant and never cross the boundary
/// ([`vitaslop_transpiler::InlineOp::RetConst`]).
///
/// # Why this list is written out rather than derived
/// "The handler currently returns 0" is not the admissibility test; "the handler is DEFINED
/// as a constant return" is. A stub that grows a body later must lose its inline form in the
/// same edit, and a list in one place is what makes that a visible edit rather than a silent
/// divergence between a dispatch arm and the code emitted for it. `the_inlined_stubs_are_stubs`
/// in `vitaslop-native/tests/inline_imports.rs` asserts each one still dispatches to a bare
/// return.
///
/// # What these cost, which is why a no-op is worth inlining at all
/// MEASURED in desktop Chrome on a retail racer's race: `sceNgsPatchGetInfo` and
/// `sceNgsVoicePatchSetVolumesMatrix` are **198 calls per guest frame each**, together 32% of
/// every host call the title makes, at ~1.14 us of pure crossing each.
///
/// >>> THE TWO PATCH-VOLUME CALLS ARE NOT HERE ANY MORE, AND THEY NEVER SHOULD HAVE BEEN.
/// They were listed when they were stubs; they then grew the bodies that apply a routing
/// volume to the mixer, and stayed listed - so every build that inlines played every NGS
/// voice at unity while the dispatch arm looked right. MEASURED on a fighting title: the mix
/// peaked at 3.1x full scale and clipped 16% of its grains, its stage music buried under
/// full-level crowd and effects. `the_inlined_stubs_are_stubs` could not catch it: the bodies
/// change only HOST state, and the test compares guest memory.
///
/// `sceKernelSetGPO` is here for the same reason and needs one extra word: its handler writes
/// `VitaState::gpo`, which NOTHING reads - it is a devkit LED - and logs at `vitaslop::gpo`.
/// It is withheld while that log target is selected, the same way the uniform forms are
/// withheld while their diagnostics are on: an instrument that reports nothing because the
/// call it watches was inlined imitates its own subject
/// [[vitaslop-instrument-failure-imitating-its-subject]].
/// >>> THE CALLS WHOSE HANDLER READS OR WRITES THE VFP ARGUMENT FILE: a `float`/`double`
/// parameter (AAPCS-VFP passes it in s0.., not r0..r3) or a float return (s0).
///
/// A frontend that marshals only the core argument registers across a host call - the
/// browser's traps read r0..r3, sp, lr and pc and leave every other lane ZERO, because a
/// getter per lane on every call is most of what a call costs there - has to widen the read
/// for exactly these, or the handler sees 0.0 for every float it is passed. MEASURED on an
/// action title in the desktop browser: `sceGxmDepthStencilSurfaceSetBackgroundDepth(1.0)`
/// arrived as 0.0, every world pass cleared its depth to 0 under a LESS test, every draw
/// failed it, and the picture was its sky alone and then black, forever - while the same
/// module on the desktop, which passes the whole file, drew the world.
///
/// The return direction needs it too: a handler RETURNING 0.0 into a lane the frontend
/// never read compares equal to the zero it started from, so the write-back skips it and the
/// guest reads whatever s0 held before the call.
///
/// `every_float_handler_is_listed` (below) scans the handlers' signatures and fails when one
/// takes or returns a float and its NID is missing here, so a new float handler cannot be
/// added silently.
pub fn float_abi(func_nid: u32) -> bool {
    matches!(
        func_nid,
        gxm_nid::SET_VIEWPORT
            | gxm_nid::SET_W_CLAMP_VALUE
            | gxm_nid::DEPTH_STENCIL_SURFACE_SET_BACKGROUND_DEPTH
            | gxm_nid::DEPTH_STENCIL_SURFACE_GET_BACKGROUND_DEPTH
            | ngs_nid::VOICE_PATCH_SET_VOLUME
            | pvf_nid::SET_EM
            | pvf_nid::SET_RESOLUTION
            | pvf_nid::SET_CHAR_SIZE
            | pvf_nid::SET_SKEW_VALUE
            | pvf_nid::PIXEL_TO_POINT_H
            | pvf_nid::PIXEL_TO_POINT_V
            | sv_nid::MOTION_ROTATE_YAW
    )
}

fn stub_inline_op(func_nid: u32) -> Option<vitaslop_transpiler::InlineOp> {
    use crate::nid::{ngs as n, sysmem as sm};
    let is_stub = matches!(
        func_nid,
        n::SYSTEM_SET_FLAGS
            | n::VOICE_BYPASS_MODULE
            | n::VOICE_GET_PARAMS_OUT_OF_RANGE
            | n::SYSTEM_LOCK
            | n::SYSTEM_UNLOCK
    );
    if is_stub {
        return Some(vitaslop_transpiler::InlineOp::RetConst { value: 0 });
    }
    // `sceKernelSetGPO` returns VOID, so its handler leaves r0 holding the argument - which
    // makes it a `Nop` and not a `RetConst { value: 0 }`. Handing back 0 where the call used
    // to hand back its own argument is a different program, and `the_inlined_stubs_are_stubs`
    // catches exactly that (it did).
    (func_nid == sm::SET_GPO && !gpo_log_selected()).then_some(vitaslop_transpiler::InlineOp::Nop)
}

/// Whether the log filter names the `vitaslop::gpo` target, which WITHHOLDS the inline form
/// for `sceKernelSetGPO`. See [`stub_inline_op`].
fn gpo_log_selected() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::log_filter().contains("gpo"))
}

/// `VITASLOP_NO_INLINE_STUBS`: route the constant-return stubs through the host, leaving
/// every other inline form on.
///
/// A SCOPED A/B switch like the others, and here it is mostly a DIAGNOSTIC switch rather than
/// a price tag: an inlined call is absent from the call histogram, and the histogram is how
/// "which unimplemented calls does this title make" gets answered. Set this and every stub is
/// back on the host and back in the counts. The link line that lists what was inlined says the
/// same thing without a rerun.
///
/// Read through [`crate::knobs`] and listed in `OVERRIDABLE`, so a live page on a PHONE can
/// throw it between two runs of one build - which is the machine where a crossing is ~20 us and
/// this family is worth the most. Read at LINK time, so it must be set for the whole run.
fn no_inline_stubs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::flag("VITASLOP_NO_INLINE_STUBS"))
}

/// The three NIDs [`no_inline_clib`] scopes over. Named here rather than tested against
/// `libkernel::inline_op`'s output, because the switch is about which CALLS are rerouted and
/// the answer must not change if a fourth form is ever added to that function for a NID this
/// switch was never meant to cover.
fn is_clib_bulk(func_nid: u32) -> bool {
    use crate::nid::libkernel as lk;
    matches!(
        func_nid,
        lk::CLIB_MEMCPY | lk::CLIB_MEMSET | lk::CLIB_MEMCMP
    )
}

/// `VITASLOP_NO_INLINE_CLIB`: route `sceClibMemcpy`, `sceClibMemset` and `sceClibMemcmp`
/// through the host, leaving every other inline form on.
///
/// A SCOPED A/B switch like [`no_inline_lwmutex`], and it is BOTH of the things those two
/// switches are separately: a price tag and a correctness falsifier.
///
/// As a price tag, it is the only way to learn what this family is worth. The three are 13%
/// of a real title's host calls, so turning the whole mechanism off to measure them buys a
/// baseline that also moves ~11,000 other calls a frame and every preemption point with them
/// - against which 500,000 crossings over a run are not separable.
///
/// As a falsifier, it is the switch to reach for first if a title ever renders differently
/// after this change. These forms are the first that WRITE a range the guest sizes, so they
/// are the first that could plausibly corrupt memory rather than merely answer wrongly - and
/// they are also the first that owe the guest-store dirty map a range stamp, which is a
/// browser-only path a desktop run cannot exercise at all. Both arms write the same bytes by
/// construction (the handler and `emit_dirty_range`'s `memory.copy` do the same move), so a
/// picture that CHANGES when this is set is a real divergence and one that does not clears
/// the forms.
///
/// Read through [`crate::knobs`] and listed in `OVERRIDABLE`, so a live page on a PHONE can
/// throw it between two runs of one build - which is the only machine whose answer counts.
/// Read at LINK time, so it must be set for the whole run.
fn no_inline_clib() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::flag("VITASLOP_NO_INLINE_CLIB"))
}

/// The two NIDs [`no_inline_reserve`] and the poison knob scope over.
fn is_uniform_reserve(func_nid: u32) -> bool {
    use crate::nid::gxm as g;
    matches!(
        func_nid,
        g::RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER | g::RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER
    )
}

/// `VITASLOP_NO_INLINE_RESERVE`: route `sceGxmReserve{Vertex,Fragment}DefaultUniformBuffer`
/// through the host, leaving every other inline form on.
///
/// A SCOPED A/B switch like [`no_inline_texture`], and for the same two reasons at once.
/// As a price tag it is the only way to weigh this family: it is 1,189 crossings a frame on
/// one title, and the whole-mechanism switch moves ~11,000 and every preemption point with
/// them, so that baseline cannot separate it. As a falsifier it is the first thing to reach
/// for if a title's uniforms ever look wrong after this change - both arms compute the same
/// buffer from the same three words (`gxmctx::UNIFORM_RING_*` and the handle's memoised
/// size), so a picture that CHANGES when this is set is a real divergence between the two
/// writers and one that does not clears the form.
///
/// Read through [`crate::knobs`] and listed in `OVERRIDABLE`, so a live page on a PHONE can
/// throw it between two runs of one build. Read at LINK time, so it must be set for the
/// whole run.
fn no_inline_reserve() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::flag("VITASLOP_NO_INLINE_RESERVE"))
}

/// Whether `VITASLOP_GXM_UNIFORM_POISON` is on, which WITHHOLDS the inline reserve.
///
/// Not a knob of its own - it is the diagnostic that fills a freshly reserved vertex buffer
/// with a quiet NaN so a lane the guest never wrote is distinguishable from one it wrote
/// zero into (`crate::host::poison_uniform_buffer`). An inlined call never reaches the host,
/// so the fill would simply stop happening and the instrument would report "the guest wrote
/// every lane" for every draw - an instrument whose failure imitates its subject
/// [[vitaslop-instrument-failure-imitating-its-subject]]. So the form is withheld while the
/// poison is on rather than emitting an approximation of it.
fn uniform_poison() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::var_os("VITASLOP_GXM_UNIFORM_POISON").is_some())
}

/// `VITASLOP_NO_INLINE_UNIFORM_DATA`: route `sceGxmSetUniformDataF` through the host,
/// leaving every other inline form on.
///
/// The scoped A/B switch for the largest single host call a real title has left once the
/// draw state, the texture binds and the default-uniform reserves are inlined - **1,106
/// calls a frame on a retail race, 58% of what it still makes.** It is also the
/// falsifier to reach for first if a title's uniforms ever look wrong after this change,
/// which matters more here than for the other forms: this one writes the bytes a shader
/// reads, so a fault in it is a wrong PICTURE rather than a missing one.
///
/// Read through [`crate::knobs`] and listed in `OVERRIDABLE`, so a live page on a PHONE can
/// throw it between two runs of one build. Read at LINK time, so it must be set for the
/// whole run.
fn no_inline_uniform_data() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::flag("VITASLOP_NO_INLINE_UNIFORM_DATA"))
}

/// Whether `VITASLOP_UNIFORM_WATCH` names anything, which WITHHOLDS the inline form.
///
/// The watch names the guest code that wrote a uniform, and it lives inside the handler
/// (`vita::gxm::report_uniform_write`). An inlined call never reaches the host, so with the
/// form on, the one instrument for "who wrote this uniform" would report NOTHING and read as
/// "nobody writes it" - the failure mode
/// [[vitaslop-instrument-failure-imitating-its-subject]] is about. Same treatment
/// [`uniform_poison`] gets, and for the same reason.
fn uniform_watch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::knobs::var("VITASLOP_UNIFORM_WATCH").is_ok_and(|s| !s.trim().is_empty())
    })
}

/// `VITASLOP_NO_INLINE_LWMUTEX`: route the lightweight-mutex lock and unlock through the
/// host, leaving every other inline form on.
///
/// A SCOPED A/B switch, and it exists because the whole-mechanism one
/// ([`no_inline_imports`]) cannot answer what one family is worth. Turning everything off
/// changes ~11,000 host calls a frame and moves every preemption point with them; against
/// that baseline a family worth ~1,000 calls is inside the noise, which is exactly the
/// position the draw-state work was left in on the browser.
///
/// It also has to be reachable from a PHONE, which is the only machine whose answer counts
/// (a desktop crossing is cheap enough that a count-based win barely registers there). So
/// it is read through [`crate::knobs`] and listed in `OVERRIDABLE`, and a live page can
/// throw it between two runs of the same build.
///
/// Read at LINK time, so it must be set for the whole run.
fn no_inline_lwmutex() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::flag("VITASLOP_NO_INLINE_LWMUTEX"))
}

/// `VITASLOP_NO_INLINE_MUTEX`: route `sceKernelLockMutex`/`sceKernelUnlockMutex` through the
/// host, leaving every other inline form on.
///
/// The scoped A/B arm for the heavyweight lock pair, and the falsifier for the one change it
/// rests on - the mutex's ownership moving out of `VitaState` and into guest memory
/// ([`crate::vita::kmutex`]). With the knob set the emitted form is gone but the TABLE is still
/// where the state lives, so a run that differs between the arms is the emitted code, and one
/// that differs from a build before the table is the move. Two questions, and only this
/// separates them.
fn no_inline_mutex() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::flag("VITASLOP_NO_INLINE_MUTEX"))
}

/// `VITASLOP_NO_INLINE_TEXTURE`: route `sceGxmSetFragmentTexture` through the host,
/// leaving every other inline form on.
///
/// A SCOPED A/B switch like [`no_inline_lwmutex`], but it exists for a different reason, and
/// the difference is the point: this one is a CORRECTNESS falsifier, not a price tag. The
/// inline copy form took over a call every fragment texture bind in the title goes through
/// (1,275 a frame in a race), so it is the one change that can make a texture DISAPPEAR - and
/// the report that some text went missing came from a phone, against a build whose desktop
/// "verification" compared two different screens. Without a knob, answering it means
/// rebuilding an old revision and getting the user to run it; with one, it is a line typed
/// into the live page's knobs box and one run.
///
/// It only answers anything because both paths write the SAME bytes: the handler ends in
/// `gxmctx::set_texture_binding` and the emitted code writes that slot directly, held together
/// by `the_texture_binding_layout_is_closed`. So a picture that CHANGES when this is set is a
/// real divergence between the two writers, and one that does not clears the inline form.
///
/// Read at LINK time, so it must be set for the whole run.
fn no_inline_texture() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::flag("VITASLOP_NO_INLINE_TEXTURE"))
}

/// Which of the two writers of the context's texture slots reach the host this run, as
/// `(direct binds, precomputed-state binds)`.
///
/// Read by the empty-bindings report, which counts both and must say which half of its own
/// tally is complete: a report that presents a partial count as a complete one is worse than no
/// count [[vitaslop-inlined-host-calls-escape-both-watchpoints]].
///
/// **The two knobs are NOT interchangeable, and reading them as if they were cost a run.**
/// `VITASLOP_NO_INLINE_TEXTURE` routes only `sceGxmSetFragmentTexture`; the
/// `BindPrecomputedState` form stays inlined under it, so a run with that knob set reports
/// `0 precomputed-state binds` on a title making thousands of them. Only
/// `VITASLOP_NO_INLINE_IMPORTS` makes both halves complete.
pub(crate) fn texture_slot_writers_are_host_routed() -> (bool, bool) {
    let all = no_inline_imports();
    (all || no_inline_texture(), all)
}

/// `VITASLOP_NO_INLINE_IMPORTS`: route every host call through the host, even the
/// ones the transpiler could emit inline.
///
/// This is the A/B switch for the inline mechanism, and it earns its keep because
/// inlining changes how much wasm the guest executes, which changes fuel consumption,
/// which changes WHERE the preemptive scheduler switches threads - so an inlined build
/// legitimately reports a different determinism signature without computing anything
/// differently. Turning inlining off is how a signature is compared against a
/// pre-inlining run, which is the only way to tell a real behaviour change from that
/// re-interleaving. Read at LINK time, so it must be set for the whole run.
///
/// Read through [`crate::knobs`], not `std::env`. The browser has no environment
/// [[vitaslop-browser-has-no-env]], so an `env` read here made the A/B switch for the whole
/// inline mechanism unreachable on the ONE engine whose host-call cost is the reason the
/// mechanism exists: a phone pays ~36% of its host-call time in the CROSSING, against a
/// desktop where inlining ~1,089 calls a frame is worth 3.5%. Measuring what inlining buys
/// there could only ever be extrapolated from here. Exactly the defect the call-site
/// profiler below had, and for the same reason.
///
/// (Do not name another knob with its literal `VITASLOP_*` token in a doc comment here: the
/// `KNOBS.md` indexer treats any such token as a READ SITE, and the cross-reference then
/// overwrites that knob's real entry with this one's summary.)
fn no_inline_imports() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::flag("VITASLOP_NO_INLINE_IMPORTS"))
}

/// >>> EVERY SETTING THAT DECIDES WHICH IMPORTS ARE EMITTED INLINE, as a short token for a
/// compiled-module cache key. These choices are made here at LINK time and baked into the
/// module, so a cache named only by the transpiler's own settings served the INLINED module
/// to a run that had switched an inline family off - MEASURED: a lightweight-mutex A/B
/// loaded the cached module in 68 ms and measured the very form it meant to remove. Every
/// reader the link consults belongs in this list; a new one that is missing makes its own
/// A/B silently void on any cached boot.
pub fn inline_settings_fingerprint() -> String {
    let bits = [
        no_inline_imports(),
        no_inline_stubs(),
        no_inline_delay(),
        no_inline_clib(),
        no_inline_reserve(),
        no_inline_uniform_data(),
        no_inline_lwmutex(),
        no_inline_mutex(),
        no_inline_texture(),
        smp_lwmutex_inline(),
    ];
    let word = bits.iter().enumerate().fold(0u32, |w, (i, &b)| w | (u32::from(b) << i));
    format!(";inline{word:x}")
}

/// Diagnostic call-site profiler (`VITASLOP_DBG_CALLSITES`): counts host calls
/// keyed by (function NID, guest return address). A busy-wait spin shows up as one
/// (nid, lr) pair with an enormous count - the exact instruction to investigate.
///
/// Read through [`crate::knobs`], not `std::env`. The browser has no environment
/// [[vitaslop-browser-has-no-env]], so an `env` read here made this profiler
/// unreachable on the one engine whose host-call cost is in question: a phone spends
/// ~16 ms of a 56 ms guest frame on ~4,950 host calls, and "which NIDs are those"
/// could only be asked of the desktop.
/// Also SAMPLABLE at runtime, for the same reason the browser's host-call timer is: the guest
/// stack scan it does per call costs roughly as much as the call, so pinning it on for a whole
/// run means the only way to learn which NIDs are hot is to run at half speed for as long as you
/// want to watch. A caller that samples it for a window at a time gets the same histogram at a
/// fraction of the cost - the counts are cumulative, so a sampled window is a fair sample of
/// the calls made during it.
static DBG_CALLSITES: LazyLock<bool> =
    LazyLock::new(|| crate::knobs::flag("VITASLOP_DBG_CALLSITES"));

/// Sampling override for [`DBG_CALLSITES`], set by a frontend that profiles in bursts.
static DBG_CALLSITES_SAMPLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn the call-site profiler on or off for the next stretch of the run.
pub fn set_callsite_profiling(on: bool) {
    DBG_CALLSITES_SAMPLED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the profiler is recording right now, for an observer OUTSIDE the run - a watchdog
/// that reports nothing has to be able to say whether that is "nothing happened" or "nothing
/// was being recorded", and those are opposite readings.
pub fn callsite_profiling_on() -> bool {
    callsite_profiling()
}

/// Whether the profiler is recording right now - the knob forces it on permanently, and a
/// frontend can sample it on top of that.
#[inline]
fn callsite_profiling() -> bool {
    *DBG_CALLSITES || DBG_CALLSITES_SAMPLED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The guest code range scanned for the game-level caller in [`dispatch`] (env
/// `VITASLOP_CODE_RANGE=lo-hi`, hex). A title's executable module is not always in
/// the same place, so the profiler's "skip the libc/lock veneer, find the first
/// return address in the game's own code" heuristic needs the right window. Default
/// covers a typical executable's .text just above IMAGE_BASE.
static CALLSITE_CODE_RANGE: LazyLock<(u32, u32)> = LazyLock::new(|| {
    std::env::var("VITASLOP_CODE_RANGE")
        .ok()
        .and_then(|s| {
            let (lo, hi) = s.split_once('-')?;
            let p = |x: &str| u32::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
            Some((p(lo)?, p(hi)?))
        })
        .unwrap_or((0x8110_0000, 0x8130_0000))
});
static CALLSITE_HIST: Mutex<BTreeMap<(u32, u32), u64>> = Mutex::new(BTreeMap::new());

/// Print the guest call chain the first time a chosen NID is called from each thread
/// (env `VITASLOP_BACKTRACE=<func-nid-hex>[@LO-HI]`, the frame window optional). The
/// scan range is [`CALLSITE_CODE_RANGE`], so `VITASLOP_CODE_RANGE` widens it to a
/// title whose own code sits outside the default window.
static BACKTRACE_AT: LazyLock<Option<(u32, u64, u64)>> = LazyLock::new(|| {
    let s = std::env::var("VITASLOP_BACKTRACE").ok()?;
    let (nid_s, win) = match s.split_once('@') {
        Some((n, w)) => (n, parse_frame_window(w)),
        None => (s.as_str(), (0, u64::MAX)),
    };
    let nid_ = u32::from_str_radix(nid_s.trim().trim_start_matches("0x"), 16).ok()?;
    Some((nid_, win.0, win.1))
});
/// (nid, thread, CALL SITE) triples already reported, so the backtrace prints once per
/// distinct site instead of every frame.
///
/// >>> THE SITE BELONGS IN THE KEY, and leaving it out cost a whole investigation. Keyed on
/// (nid, thread) alone, the diagnostic reports whichever call a thread happens to make FIRST -
/// and for a call as common as `sceKernelGetSemaInfo` that is almost never the one being
/// hunted. The line it prints looks exactly like the line it would print for the right call,
/// so its registers get read as the right object's.
///
/// >>> AND THE IMMEDIATE `lr` IS NOT THE SITE when the title routes the call through a
/// WRAPPER, which is the normal shape: one game wraps every semaphore operation in a
/// `GetSemaInfo`-then-`SignalSema` helper, so every signal a thread makes - nine different
/// semaphores, from nine unrelated subsystems - shares the one `lr` and the key collapses to
/// (nid, thread). MEASURED: a run hunting which site signals one particular uid got exactly
/// ONE line for the whole main thread, naming a different uid, and the collapse is invisible
/// because a single plausible line is what a working instrument prints too. So the key is a
/// fold of the whole CHAIN, which separates callers that share a wrapper; the cost is one
/// stack scan per call of the chosen NID, which is env-gated to begin with.
static BACKTRACE_DONE: Mutex<std::collections::BTreeSet<(u32, i32, u64)>> =
    Mutex::new(std::collections::BTreeSet::new());

/// How many distinct chains one `VITASLOP_BACKTRACE` run may print. A stack SCAN can pick up
/// stale slots, so two calls from one site can fold differently and the report is no longer
/// bounded by the number of sites; past this it stops and says so rather than filling the log.
const BACKTRACE_CAP: usize = 200;

/// Ordered-timeline trace (env `VITASLOP_TRACE_ORDER`): print every *meaningful*
/// host call live, in global order, with a monotonic index and thread id. Unlike
/// the counting profiler this shows the boot NARRATIVE and the exact point it
/// flatlines into a pure lock/poll spin. The high-frequency lock/unlock, shader-
/// reflection and per-draw GXM state calls are filtered so the interesting sequence
/// is not drowned out (a single front-end frame issues thousands of `sceGxmSet*`).
///
/// The value is a DISPLAY-FRAME WINDOW, because the interesting moment is usually
/// thousands of frames into a boot and tracing from frame 0 costs hundreds of
/// megabytes and minutes of wall time to reach it: `1`/`all` traces everything,
/// `LO-HI` traces an inclusive range, `LO-` traces from `LO` to the end. Anything
/// outside the window costs one integer compare.
static TRACE_ORDER: LazyLock<Option<(u64, u64)>> = LazyLock::new(|| {
    std::env::var("VITASLOP_TRACE_ORDER")
        .ok()
        .map(|s| parse_frame_window(&s))
});
static TRACE_ORDER_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `VITASLOP_HOSTCALL_WATCH=<hex addr>[,<hex addr>...]` - print every host call that passes one
/// of these guest addresses in any of its first four arguments.
///
/// This is the "what was ever done to this object" watch, and it is the one of the three that
/// can see an ABSENCE. A `SceGxmTexture` that reads as sixteen zero bytes at bind time was
/// either never initialised or initialised somewhere else, and no watchpoint on WRITES can tell
/// those apart - neither fires. A complete list of the calls that did name the struct settles
/// it: if `sceGxmTextureInitLinear` is not in it, the guest never called it.
static HOSTCALL_WATCH: LazyLock<Option<std::collections::HashSet<u32>>> = LazyLock::new(|| {
    let spec = std::env::var("VITASLOP_HOSTCALL_WATCH").ok()?;
    let set: std::collections::HashSet<u32> = spec
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            u32::from_str_radix(s.trim_start_matches("0x"), 16).unwrap_or_else(|e| {
                panic!("VITASLOP_HOSTCALL_WATCH: {s:?} is not a hex address: {e}")
            })
        })
        .collect();
    (!set.is_empty()).then_some(set)
});

/// Parse a diagnostic's display-frame window: `LO-HI` inclusive, `LO-` open-ended,
/// and anything else (including `1` and `all`) the whole run. A malformed bound is
/// the whole run rather than silently a different window.
fn parse_frame_window(spec: &str) -> (u64, u64) {
    let spec = spec.trim();
    match spec.split_once('-') {
        Some((lo, hi)) => {
            let lo = lo.trim().parse::<u64>().unwrap_or(0);
            let hi = if hi.trim().is_empty() {
                u64::MAX
            } else {
                hi.trim().parse::<u64>().unwrap_or(u64::MAX)
            };
            (lo, hi)
        }
        None => (0, u64::MAX),
    }
}

/// Describe a host call exactly as the guest made it: `r0`-`r3`, `lr`/`sp`, the first
/// few stack words (arguments five and up, under AAPCS), and a short dump of whatever
/// each pointer-looking argument points at.
///
/// This is the RE tool for a library with NO PUBLISHED PROTOTYPE. The NID database gives
/// a name and nothing else, and the title's own call is then the only evidence for the
/// signature: which arguments are pointers, how big a work area is, what a descriptor's
/// leading fields hold. Printed by the unimplemented-NID hard-fail, which is the moment
/// that evidence is on the wire.
///
/// A "pointer" here is any value inside the guest address space; that over-selects (a
/// large integer looks like one), so the dump is EVIDENCE, never a decoded signature.
fn describe_call_args(ctx: &mut crate::host::GuestCtx) -> String {
    use core::fmt::Write;
    let base = ctx.base;
    let lo = base;
    let hi = base.saturating_add(0x2000_0000);
    let sp = ctx.regs[13];
    let mut s = String::new();
    let _ = writeln!(
        s,
        "  call: r0={:#010x} r1={:#010x} r2={:#010x} r3={:#010x} lr={:#010x} sp={sp:#010x}",
        ctx.regs[0], ctx.regs[1], ctx.regs[2], ctx.regs[3], ctx.regs[14],
    );
    let stack: Vec<String> = (0..4)
        .map(|i| format!("{:#010x}", ctx.read_u32(sp.wrapping_add(i * 4))))
        .collect();
    let _ = writeln!(s, "  stack args (sp+0..12): [{}]", stack.join(" "));
    for (i, &v) in [ctx.regs[0], ctx.regs[1], ctx.regs[2], ctx.regs[3]]
        .iter()
        .enumerate()
    {
        if !(lo..hi).contains(&v) {
            continue;
        }
        let words: Vec<String> = (0..8)
            .map(|k| format!("{:#010x}", ctx.read_u32(v.wrapping_add(k * 4))))
            .collect();
        let _ = writeln!(s, "  *r{i} ({v:#010x}): [{}]", words.join(" "));
    }
    s
}

/// The plausible RETURN ADDRESSES on the calling thread's stack, innermost first.
///
/// A host call has no guest backtrace: the guest's frames are wasm frames the host cannot
/// walk, and `lr` names only the immediate caller. What the stack DOES hold is every
/// frame's saved `lr`, and a Thumb return address is recognisable - it is in the loaded
/// image and odd. That is not a real unwind (a saved data word can look like one), but it
/// is enough to name the code path that made a call, which is the whole question when a
/// title asks for something absurd.
pub fn guest_return_trail(ctx: &crate::host::GuestCtx, words: u32) -> String {
    let sp = ctx.regs[13];
    let lo = ctx.base;
    let hi = ctx.base.saturating_add(0x0200_0000);
    let mut out = Vec::new();
    for i in 0..words {
        let v = ctx.read_u32(sp.wrapping_add(i * 4));
        if v & 1 == 1 && (lo..hi).contains(&v) {
            out.push(format!("{:#010x}", v & !1));
        }
    }
    out.join(" <- ")
}

/// Print the hottest call sites (by count) gathered when `VITASLOP_DBG_CALLSITES` is
/// set. Call from a probe after the run to localize a spin.
pub fn dump_call_sites(top: usize) {
    eprintln!("{}", call_sites_report(top));
}

/// Forget every call site recorded so far, so the counts that follow describe a WINDOW
/// rather than the run.
///
/// A boot-inclusive tally and a steady-gameplay tally measure different programs, and the
/// difference is not small: on one title `sceKernelDelayThread` reads as the #1 call from
/// boot, and ~46,000 of that total is a single LOADING-phase call site that appears in no
/// steady window at all. Ranking work to remove off a cumulative tally has mis-ranked this
/// project's host-call list three times. Differencing two samples answers the same
/// question, but only if somebody remembers to take two - this makes the windowed reading
/// the cheap one.
pub fn reset_call_sites() {
    CALLSITE_HIST.lock().unwrap().clear();
}

/// The call-site tally as it stands right now, for DIFFERENCING two samples taken while the
/// run is still going.
///
/// [`reset_call_sites`] gives a window to anything that can call it at both ends. A run that
/// HANGS cannot: the frame that would close the window never arrives, so the only reading
/// available is the cumulative one, and a cumulative tally on a hung run is mostly the boot
/// that got there. Two snapshots seconds apart are a window that needs no cooperation from
/// the guest at all, which is what a watchdog observing from outside has to work with.
pub fn call_sites_snapshot() -> BTreeMap<(u32, u32), u64> {
    CALLSITE_HIST.lock().unwrap().clone()
}

/// The calls made SINCE `before`, hottest first - the same shape as [`call_sites_report`] but
/// over a window rather than from boot.
///
/// Returns `None` when nothing at all was called in the window, which is a real reading and
/// not an empty report: it says the guest is burning CPU in code that makes no host calls, and
/// that is a different instrument's question ([`crate::vita::dump_call_sites`] cannot see it).
pub fn call_sites_delta_report(before: &BTreeMap<(u32, u32), u64>, top: usize) -> Option<String> {
    use std::fmt::Write;
    let after = call_sites_snapshot();
    let mut delta: BTreeMap<(u32, u32), u64> = BTreeMap::new();
    for (k, n) in after.iter() {
        let d = n.saturating_sub(*before.get(k).unwrap_or(&0));
        if d > 0 {
            delta.insert(*k, d);
        }
    }
    if delta.is_empty() {
        return None;
    }
    let mut per_nid: BTreeMap<u32, u64> = BTreeMap::new();
    for ((nid_, _), n) in delta.iter() {
        *per_nid.entry(*nid_).or_default() += n;
    }
    let total: u64 = delta.values().sum();
    let mut byn: Vec<_> = per_nid.iter().collect();
    byn.sort_by(|a, b| b.1.cmp(a.1));
    let mut v: Vec<_> = delta.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1));
    let mut s = format!(
        "--- calls IN THE WINDOW by NID: count ({total} total) ---
"
    );
    for (nid_, n) in byn.into_iter().take(top) {
        let _ = writeln!(s, "  {n:>12}  {}", nid::name(*nid_));
    }
    let _ = writeln!(
        s,
        "--- hottest call sites IN THE WINDOW (nid, caller lr): count ---"
    );
    for ((nid_, lr), n) in v.into_iter().take(top) {
        let _ = writeln!(s, "  {n:>12}  {} @ lr={lr:#010x}", nid::name(*nid_));
    }
    Some(s)
}

/// The hottest call sites as text, so a live session can print them too rather than only
/// an after-the-run probe. Counts are CUMULATIVE from boot (or from the last
/// [`reset_call_sites`]), which is what makes them useful: sample twice around a known
/// number of display frames and the difference is calls-per-frame, which is how you tell a
/// title pacing itself off the display from one running its own loop at a rate we are not
/// presenting at.
pub fn call_sites_report(top: usize) -> String {
    use std::fmt::Write;
    let h = CALLSITE_HIST.lock().unwrap();
    if h.is_empty() {
        return "no call sites recorded - set VITASLOP_DBG_CALLSITES=1 on the run".into();
    }
    // Aggregate per NID as well as per call site: "how often does this title ask for the
    // time" is a question about the NID, not about which of its call sites asked.
    let mut per_nid: BTreeMap<u32, u64> = BTreeMap::new();
    for ((nid_, _), n) in h.iter() {
        *per_nid.entry(*nid_).or_default() += n;
    }
    let mut v: Vec<_> = h.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1));
    let mut byn: Vec<_> = per_nid.iter().collect();
    byn.sort_by(|a, b| b.1.cmp(a.1));
    let mut s = String::from("--- calls by NID: count ---\n");
    for (nid_, n) in byn.into_iter().take(top) {
        let _ = writeln!(s, "  {n:>12}  {}", nid::name(*nid_));
    }
    let _ = writeln!(s, "--- hottest call sites (nid, caller lr): count ---");
    for ((nid_, lr), n) in v.into_iter().take(top) {
        let _ = writeln!(s, "  {n:>12}  {} @ lr={lr:#010x}", nid::name(*nid_));
    }
    s
}

/// Route a NID call straight to its handler. Function NIDs are globally unique, so
/// one match over every implemented NID is unambiguous; `library_nid` is only for
/// logging an unimplemented call. This is a single decision - the compiler lowers
/// the match to one binary-decision tree / jump table - rather than the old chain
/// that re-probed each module's own match in turn (up to ~13 calls deep on a cold
/// NID). At tens of millions of host calls per frame that flat routing is the hot
/// path, so it lives in one place; the handler bodies stay in their per-module
/// files. An unhandled NID is recorded and returns 0 so the run continues and the
/// gap shows up in the capture.
pub fn dispatch(
    library_nid: u32,
    func_nid: u32,
    ctx: &mut GuestCtx,
    st: &mut VitaState,
) -> SvcOutcome {
    // The program started another one and has had its time to finish (see `vita::shell`): the
    // system ends it here, at whatever it calls next.
    if st.launch_due() {
        return SvcOutcome::Halt;
    }
    // A GXM call that names a DEFERRED context acts on that context: the host paths that act
    // on "the" context (precomputed-state binds, default-uniform reserves, ...) are pointed at
    // it for the call. Free unless the title has made a deferred context at all.
    let outcome = if library_nid == crate::nid::lib::SCE_GXM && st.is_deferred_context(ctx.arg(0)) {
        let prev = st.swap_gxm_context(ctx.arg(0));
        let outcome = dispatch_inner(library_nid, func_nid, ctx, st);
        st.swap_gxm_context(prev);
        outcome
    } else {
        dispatch_inner(library_nid, func_nid, ctx, st)
    };
    // The one mirror word a host call can change, kept current for the inlined yield - see
    // `VitaState::publish_yield_free_change`. A thread that is about to suspend gets a fresh
    // block at its next pick anyway, so only a continuing thread can read a stale word.
    if matches!(outcome, SvcOutcome::Continue) {
        st.publish_yield_free_change(ctx);
    }
    outcome
}

fn dispatch_inner(
    library_nid: u32,
    func_nid: u32,
    ctx: &mut GuestCtx,
    st: &mut VitaState,
) -> SvcOutcome {
    // A handler that returns `()` leaves the guest running; wrap its call so the arm
    // yields `Continue`. Handlers that can suspend a thread (blocking waits, the
    // frame flip, process/thread exit) return the `SvcOutcome` directly instead.
    macro_rules! cont {
        ($call:expr) => {{
            $call;
            SvcOutcome::Continue
        }};
    }

    // Diagnostic (env-gated): tally host calls by (nid, game-level caller), so a hot
    // busy-wait spin's exact site is visible without printing millions of lines. The
    // immediate LR is usually a thin libc lock wrapper, so scan the guest stack for
    // the first return address in the main module's code range - the game loop that
    // is actually spinning. Dumped by [`dump_call_sites`]. Zero cost when unset.
    if callsite_profiling() {
        let mut caller = ctx.regs[14];
        let sp = ctx.regs[13];
        let (lo, hi) = *CALLSITE_CODE_RANGE;
        for i in 0..40u32 {
            let v = ctx.read_u32(sp.wrapping_add(i * 4));
            if (lo..hi).contains(&v) {
                caller = v;
                break;
            }
        }
        *CALLSITE_HIST
            .lock()
            .unwrap()
            .entry((func_nid, caller))
            .or_insert(0u64) += 1;
    }

    // Diagnostic (env `VITASLOP_BACKTRACE`): the guest CALL CHAIN at a chosen host
    // call, once. "Which NID is being called" answers what a thread is doing; only the
    // chain answers WHERE in the game that thread is, and a stalled title's stuck
    // state machine is usually several frames up from the innermost call it makes.
    // The chain is a stack SCAN (every word in the code range, innermost first), not a
    // frame-pointer walk - ARM leaf frames often keep no frame pointer at all - so it
    // may contain stale slots; it is a set of candidates ordered by depth, not proof.
    if let Some((want_nid, lo_f, hi_f)) = *BACKTRACE_AT
        && func_nid == want_nid
        && (lo_f..=hi_f).contains(&st.cur_frame())
    {
        let (lo, hi) = *CALLSITE_CODE_RANGE;
        let sp = ctx.regs[13];
        // The chain first, because it is the KEY as well as the output: see
        // [`BACKTRACE_DONE`] for why the immediate `lr` is not enough.
        let mut fold =
            (0xcbf2_9ce4_8422_2325u64 ^ ctx.regs[14] as u64).wrapping_mul(0x100_0000_01b3);
        let mut chain = vec![format!("{:#010x}", ctx.regs[14])];
        for i in 0..256u32 {
            let v = ctx.read_u32(sp.wrapping_add(i * 4));
            if (lo..hi).contains(&v) {
                fold = (fold ^ v as u64).wrapping_mul(0x100_0000_01b3);
                chain.push(format!("{v:#010x}"));
            }
        }
        let key = (want_nid, st.current_thread(), fold);
        let fresh = {
            let mut done = BACKTRACE_DONE.lock().unwrap();
            match done.len() {
                n if n > BACKTRACE_CAP => false,
                n if n == BACKTRACE_CAP => {
                    done.insert(key);
                    eprintln!(
                        "backtrace: {BACKTRACE_CAP} distinct call chains reported for this NID; further \
                             ones are dropped. A stack SCAN can fold differently for one site when a \
                             stale slot lands in the code range, so this cap is reached by noise as \
                             readily as by real callers - narrow VITASLOP_BACKTRACE's frame window."
                    );
                    false
                }
                _ => done.insert(key),
            }
        };
        if fresh {
            // >>> AND THE REGISTER FILE, because the chain alone names CODE and the
            // question is usually about an OBJECT. A stalled state machine is read through
            // a field of a heap object this diagnostic's caller cannot name: `findref`
            // reaches a global, a store watchpoint reaches an address you already have, and
            // neither reaches `r4` [[vitaslop-a-store-watch-prints-registers-so-it-reaches-
            // heap-objects]]. The `this` pointer a wrapper was handed is sitting in a
            // register at the moment of the call, and printing it costs one line.
            let regs = (0..13)
                .map(|i| format!("r{i}={:#x}", ctx.regs[i]))
                .collect::<Vec<_>>()
                .join(" ");
            eprintln!(
                "backtrace f{} t{} {}: lr+stack candidates [{}] | sp={sp:#010x} {regs}",
                st.cur_frame(),
                st.current_thread(),
                nid::name(func_nid),
                chain.join(" ")
            );
        }
    }

    // Diagnostic (env `VITASLOP_HOSTCALL_WATCH`): every host call that names a watched guest
    // ADDRESS in any of its first four arguments, with the call, its arguments and the site.
    //
    // The question this answers is "what did the guest ever DO to this object", and neither of
    // the two watchpoints can answer it. `VITASLOP_WATCH_STORE` sees guest stores, so it is
    // blind to a host call writing the struct on the guest's behalf; `VITASLOP_HOST_WRITE_WATCH`
    // sees host writes, so it is blind to a call that should have written and did not - which is
    // exactly the interesting case for a struct that is all zeros. Watching the ARGUMENT catches
    // the call either way, including the one that was never made looking absent from a complete
    // list of the ones that were.
    if let Some(watch) = HOSTCALL_WATCH.as_ref()
        && let Some(hit) = (0..4).map(|i| ctx.arg(i)).find(|a| watch.contains(a))
    {
        eprintln!(
            "hostcall watch {hit:#x}: f{} t{} {}({:#x}, {:#x}, {:#x}, {:#x}) lr={:#010x}",
            st.cur_frame(),
            st.current_thread(),
            nid::name(func_nid),
            ctx.arg(0),
            ctx.arg(1),
            ctx.arg(2),
            ctx.arg(3),
            ctx.regs[14],
        );
    }

    // Diagnostic (env `VITASLOP_TRACE_ORDER`): live, globally-ordered timeline of
    // meaningful calls. Filters the lock/unlock and shader-reflection storm so the
    // boot sequence and its flatline-into-spin are legible. Zero cost when unset.
    if TRACE_ORDER.is_some_and(|(lo, hi)| (lo..=hi).contains(&st.cur_frame())) {
        let nm = nid::name(func_nid);
        // `VITASLOP_TRACE_ORDER_FULL=1` keeps the GXM setters and draws: the question "which
        // calls set up THIS draw" is exactly the one the noise filter would hide.
        static FULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let full = *FULL.get_or_init(|| std::env::var("VITASLOP_TRACE_ORDER_FULL").is_ok());
        let noise = !full
            && (nm.contains("LwMutex")
                || nm.contains("LockMutex")
                || nm.contains("UnlockMutex")
                || nm.starts_with("sceGxmProgram")
                || nm.starts_with("sceGxmSet")
                || nm == "sceGxmDraw"
                || nm == "sceKernelGetTLSAddr");
        if !noise {
            let seq = TRACE_ORDER_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let label = if nm == "<unknown>" {
                format!("nid:{func_nid:#010x}")
            } else {
                nm.to_string()
            };
            eprintln!(
                "[ord {seq:>7} f{:<6} t{:<3}] {label}({:#x}, {:#x}, {:#x}, {:#x}) lr={:#010x}",
                st.cur_frame(),
                st.current_thread(),
                ctx.arg(0),
                ctx.arg(1),
                ctx.arg(2),
                ctx.arg(3),
                ctx.regs[14],
            );
        }
    }

    // Diagnostic (`RUST_LOG=vitaslop::ngs=trace`): log every NGS and sceAudioOut
    // call with its first four args and caller, to see exactly how a title feeds AT9
    // data to a voice and where the final mix goes.
    if library_nid == nid::lib::SCE_NGS || library_nid == nid::lib::SCE_AUDIO {
        tracing::trace!(
            target: "vitaslop::ngs",
            name = nid::name(func_nid),
            a0 = format_args!("{:#010x}", ctx.arg(0)),
            a1 = format_args!("{:#010x}", ctx.arg(1)),
            a2 = format_args!("{:#010x}", ctx.arg(2)),
            a3 = format_args!("{:#010x}", ctx.arg(3)),
            lr = format_args!("{:#010x}", ctx.regs[14]),
            "call"
        );
    }
    // Diagnostic (`RUST_LOG=vitaslop::gxmcall=trace`, with `VITASLOP_NO_INLINE_IMPORTS=1` so the
    // inlined setters reach here too): every GXM call in order with its first four args - the
    // ORDER a title sets programs, reserves uniform buffers and draws in, which is state no
    // single call can show.
    if library_nid == nid::lib::SCE_GXM {
        tracing::trace!(
            target: "vitaslop::gxmcall",
            name = nid::name(func_nid),
            a0 = format_args!("{:#010x}", ctx.arg(0)),
            a1 = format_args!("{:#010x}", ctx.arg(1)),
            a2 = format_args!("{:#010x}", ctx.arg(2)),
            a3 = format_args!("{:#010x}", ctx.arg(3)),
            "call"
        );
    }
    crate::host::VitaState::watch_guest_range_changes(
        ctx,
        st.cur_frame(),
        Some((st.current_thread() as u32, ctx.regs[14], func_nid)),
    );
    // Every `sceNgsVoice*` call, against the voice it names - see `ngs::report_silent_play`.
    // The library test first (a compare, where the name lookup is a large match and a string
    // test on EVERY host call), and nothing once the silent-play reports are spent.
    if library_nid == crate::nid::lib::SCE_NGS
        && (st.audio_state.ngs_silent_reported < 8
            || tracing::enabled!(target: "vitaslop::ngs", tracing::Level::DEBUG))
        && crate::nid::name(func_nid).starts_with("sceNgsVoice")
    {
        ngs::trace_voice_call(
            st,
            func_nid,
            [ctx.arg(0), ctx.arg(1), ctx.arg(2), ctx.arg(3)],
        );
    }
    let outcome = match func_nid {
        // --- lwsync: lightweight mutex / cond (the hottest surface) --------------
        lw_nid::CREATE_LW_MUTEX => cont!(lwsync::create_lw_mutex(ctx, st)),
        lw_nid::GET_LW_MUTEX_INFO => cont!(lwsync::get_lw_mutex_info(ctx, st)),
        lw_nid::CREATE_LW_COND => cont!(lwsync::create_lw_cond(ctx, st)),
        lw_nid::WAIT_LW_COND | lw_nid::WAIT_LW_COND_CB => lwsync::wait_lw_cond(ctx, st),
        lw_nid::SIGNAL_LW_COND => cont!(lwsync::signal_lw_cond(ctx, st, false)),
        // SignalLwCondAll wakes every waiter; SignalLwCondTo targets one thread,
        // approximated by a broadcast (a spurious wake re-checks and re-waits).
        lw_nid::SIGNAL_LW_COND_ALL | lw_nid::SIGNAL_LW_COND_TO => {
            cont!(lwsync::signal_lw_cond(ctx, st, true))
        }
        // A lightweight mutex genuinely blocks on contention and enforces mutual
        // exclusion (keyed by its guest work-area address). The `_CB` lock variant
        // additionally processes pending callbacks - none are queued in this model, so
        // it takes the same path.
        lw_nid::LOCK_LW_MUTEX | lw_nid::LOCK_LW_MUTEX_CB | lw_nid::LOCK_LW_MUTEX_0 => {
            lwsync::lock_lw_mutex(ctx, st)
        }
        lw_nid::TRY_LOCK_LW_MUTEX | lw_nid::TRY_LOCK_LW_MUTEX_16XX => cont!(lwsync::try_lock_lw_mutex(ctx, st)),
        lw_nid::UNLOCK_LW_MUTEX | lw_nid::UNLOCK_LW_MUTEX2 | lw_nid::UNLOCK_LW_MUTEX_0 => {
            cont!(lwsync::unlock_lw_mutex(ctx, st))
        }
        lw_nid::DELETE_LW_MUTEX => cont!(lwsync::delete_lw_mutex(ctx, st)),
        // A lightweight cond has no persistent host record beyond its parked waiters
        // (keyed by work address in `wait_lw_cond`/`signal_lw_cond`), so delete is a
        // bare success.
        lw_nid::DELETE_LW_COND => cont!(lwsync::succeed(ctx)),

        // --- sync: heavyweight mutex / sema / cond / event flag -----------------
        sync_nid::CREATE_MUTEX => cont!(sync::create_mutex(ctx, st)),
        // Lock and wait can block under the preemptive scheduler (Block parks).
        // The `CB` spelling shares the handler, for the reason given at the display
        // waits: this engine delivers callbacks at host-call boundaries, so every wait is
        // already a delivery point and the distinction hardware draws does not exist here.
        sync_nid::LOCK_MUTEX | sync_nid::LOCK_MUTEX_CB => sync::lock_mutex(ctx, st, false),
        sync_nid::TRY_LOCK_MUTEX => sync::lock_mutex(ctx, st, true),
        sync_nid::UNLOCK_MUTEX => cont!(sync::unlock_mutex(ctx, st)),
        sync_nid::DELETE_MUTEX => cont!(sync::delete_object(ctx, st)),
        sync_nid::CLOSE_MUTEX => cont!(sync::delete_object(ctx, st)),
        sync_nid::CREATE_SEMA | sync_nid::CREATE_SEMA_16XX => cont!(sync::create_sema(ctx, st)),
        sync_nid::CREATE_RW_LOCK => cont!(sync::create_rwlock(ctx, st)),
        sync_nid::DELETE_RW_LOCK => cont!(sync::delete_rwlock(ctx, st)),
        // The two locks can park; everything else answers at once.
        sync_nid::LOCK_READ_RW_LOCK => sync::lock_rwlock(ctx, st, false),
        sync_nid::LOCK_WRITE_RW_LOCK => sync::lock_rwlock(ctx, st, true),
        sync_nid::TRY_LOCK_READ_RW_LOCK => cont!(sync::try_lock_rwlock(ctx, st, false)),
        sync_nid::TRY_LOCK_WRITE_RW_LOCK => cont!(sync::try_lock_rwlock(ctx, st, true)),
        sync_nid::UNLOCK_READ_RW_LOCK => cont!(sync::unlock_rwlock(ctx, st, false)),
        sync_nid::UNLOCK_WRITE_RW_LOCK => cont!(sync::unlock_rwlock(ctx, st, true)),
        // `sceKernelWaitSemaCB` is the same wait, at which the kernel also delivers
        // the calling thread's pending async callbacks. Callback delivery here is
        // driven by the scheduler (the display queue runs its callbacks on its own
        // serialized path), so there is no separate pump to run at this point - but
        // the WAIT itself is the load-bearing behaviour and must be identical, which
        // is why it shares the handler rather than getting a weaker one.
        sync_nid::WAIT_SEMA | lk_nid::WAIT_SEMA_CB => sync::wait_sema(ctx, st),
        sync_nid::SIGNAL_SEMA => cont!(sync::signal_sema(ctx, st)),
        sync_nid::POLL_SEMA => cont!(sync::poll_sema(ctx, st)),
        sync_nid::DELETE_SEMA => cont!(sync::delete_object(ctx, st)),
        sync_nid::CREATE_COND => cont!(sync::create_cond(ctx, st)),
        sync_nid::WAIT_COND => sync::wait_cond(ctx, st),
        sync_nid::SIGNAL_COND => cont!(sync::signal_cond(ctx, st, false)),
        sync_nid::SIGNAL_COND_ALL => cont!(sync::signal_cond(ctx, st, true)),
        sync_nid::DELETE_COND => cont!(sync::delete_object(ctx, st)),
        sync_nid::CREATE_EVENT_FLAG => cont!(sync::create_event_flag(ctx, st)),
        sync_nid::SET_EVENT_FLAG => cont!(sync::set_event_flag(ctx, st)),
        // A real wait: parks under the preemptive scheduler until SetEventFlag
        // satisfies the pattern (or the timeout passes).
        sync_nid::WAIT_EVENT_FLAG | sync_nid::WAIT_EVENT_FLAG_CB => sync::wait_event_flag(ctx, st),
        sync_nid::POLL_EVENT_FLAG => cont!(sync::poll_event_flag(ctx, st)),
        sync_nid::CLEAR_EVENT_FLAG => cont!(sync::clear_event_flag(ctx, st)),
        sync_nid::DELETE_EVENT_FLAG => cont!(sync::delete_object(ctx, st)),
        sync_nid::GET_SYSTEM_TIME_WIDE => cont!(sync::get_system_time_wide(ctx, st)),
        // Virtual timers: a stopwatch the guest starts and reads. `Open`/`Start`/`Stop`
        // are SceThreadmgr spellings, `Create`/`GetTime` SceLibKernel ones - one family,
        // two exporting libraries, which is why the arms sit together.
        sync_nid::CANCEL_SEMA => cont!(sync::cancel_sema(ctx, st)),
        sync_nid::CREATE_TIMER => cont!(sync::create_timer(ctx, st)),
        tm_nid::OPEN_TIMER => cont!(sync::open_timer(ctx, st)),
        tm_nid::START_TIMER => cont!(sync::start_timer(ctx, st)),
        tm_nid::GET_TIMER_TIME_WIDE => cont!(sync::get_timer_time_wide(ctx, st)),
        tm_nid::STOP_TIMER => cont!(sync::stop_timer(ctx, st)),
        tm_nid::DELETE_TIMER => cont!(sync::delete_timer(ctx, st)),
        sync_nid::GET_TIMER_TIME => cont!(sync::get_timer_time(ctx, st)),

        // --- SceVoice: no microphone, no session (see `vita::voice`) -----------
        voice_nid::INIT => cont!(voice::init(ctx, st)),
        voice_nid::END => cont!(voice::end(ctx, st)),
        voice_nid::START => cont!(voice::start(ctx, st)),
        voice_nid::STOP => cont!(voice::stop(ctx, st)),
        voice_nid::CREATE_PORT => cont!(voice::create_port(ctx, st)),
        voice_nid::DELETE_PORT => cont!(voice::delete_port(ctx, st)),
        voice_nid::CONNECT_IPORT_TO_OPORT => cont!(voice::connect(ctx, st)),
        voice_nid::DISCONNECT_IPORT_FROM_OPORT => cont!(voice::disconnect(ctx, st)),
        voice_nid::WRITE_TO_IPORT => cont!(voice::write_to_iport(ctx, st)),
        voice_nid::READ_FROM_OPORT => cont!(voice::read_from_oport(ctx, st)),
        voice_nid::GET_PORT_INFO => cont!(voice::get_port_info(ctx, st)),

        // --- libkernel: clib string/mem, threads, process ----------------------
        lk_nid::CLIB_PRINTF => cont!(libkernel::clib_printf(ctx, st)),
        lk_nid::CLIB_SNPRINTF => cont!(libkernel::clib_snprintf(ctx, st)),
        lk_nid::CLIB_VSNPRINTF => cont!(libkernel::clib_vsnprintf(ctx, st)),
        lk_nid::CLIB_VPRINTF => cont!(libkernel::clib_vprintf(ctx, st)),
        // memmove shares memcpy's read-then-write impl (tolerates overlap).
        lk_nid::CLIB_MEMCPY | lk_nid::CLIB_MEMMOVE | lk_nid::CLIB_MEMCPY_SAFE => {
            cont!(libkernel::clib_memcpy(ctx, st))
        }
        lk_nid::STACK_CHK_FAIL => libkernel::stack_chk_fail(ctx, st),
        lk_nid::CLIB_MEMSET => cont!(libkernel::clib_memset(ctx, st)),
        lk_nid::CLIB_MEMCMP => cont!(libkernel::clib_memcmp(ctx, st)),
        lk_nid::CLIB_STRNLEN => cont!(libkernel::clib_strnlen(ctx, st)),
        lk_nid::CLIB_STRNCPY => cont!(libkernel::clib_strncpy(ctx, st)),
        lk_nid::CLIB_STRNCMP => cont!(libkernel::clib_strncmp(ctx, st)),
        lk_nid::CLIB_STRCMP => cont!(libkernel::clib_strcmp(ctx, st)),
        lk_nid::CLIB_STRRCHR => cont!(libkernel::clib_strrchr(ctx, st)),
        lk_nid::CLIB_STRNCASECMP => cont!(libkernel::clib_strncasecmp(ctx, st)),
        lk_nid::CLIB_MSPACE_CREATE => cont!(libkernel::clib_mspace_create(ctx, st)),
        lk_nid::CLIB_MSPACE_DESTROY => cont!(libkernel::clib_mspace_destroy(ctx, st)),
        lk_nid::CLIB_MSPACE_MALLOC => cont!(libkernel::clib_mspace_malloc(ctx, st)),
        lk_nid::CLIB_MSPACE_MEMALIGN => cont!(libkernel::clib_mspace_memalign(ctx, st)),
        lk_nid::CLIB_MSPACE_FREE => cont!(libkernel::clib_mspace_free(ctx, st)),
        lk_nid::CREATE_THREAD => cont!(libkernel::create_thread(ctx, st)),
        lk_nid::START_THREAD => libkernel::start_thread(ctx, st),
        // Join can block under the preemptive scheduler.
        // ...CB is the same join with callback delivery; see `WAIT_SEMA_CB` above.
        lk_nid::WAIT_THREAD_END | lk_nid::WAIT_THREAD_END_CB => libkernel::wait_thread_end(ctx, st),
        lk_nid::GET_THREAD_ID => cont!(libkernel::get_thread_id(ctx, st)),
        lk_nid::GET_THREAD_EXIT_STATUS => cont!(libkernel::get_thread_exit_status(ctx, st)),
        lk_nid::GET_TLS_ADDR => cont!(libkernel::get_tls_addr(ctx, st)),
        lk_nid::GET_EVENT_FLAG_INFO => sync::get_event_flag_info(ctx, st),
        lk_nid::CREATE_MSG_PIPE => cont!(libkernel::msg_pipe_create(ctx, st)),
        tm_nid::DELETE_MSG_PIPE => cont!(libkernel::msg_pipe_delete(ctx, st)),
        lk_nid::CANCEL_MSG_PIPE => cont!(libkernel::msg_pipe_cancel(ctx, st)),
        lk_nid::BACKTRACE_SELF => cont!(libkernel::backtrace_self(ctx, st)),
        lk_nid::GET_RW_LOCK_INFO => cont!(sync::get_rwlock_info(ctx, st)),
        lk_nid::SEND_MSG_PIPE | lk_nid::TRY_SEND_MSG_PIPE => cont!(libkernel::msg_pipe_send(ctx, st)),
        lk_nid::RECEIVE_MSG_PIPE => libkernel::msg_pipe_receive(ctx, st, false),
        lk_nid::TRY_RECEIVE_MSG_PIPE => libkernel::msg_pipe_receive(ctx, st, true),
        lk_nid::GET_THREAD_TLS_ADDR => cont!(libkernel::get_thread_tls_addr(ctx, st)),
        lk_nid::GET_RANDOM_NUMBER => cont!(libkernel::get_random_number(ctx, st)),
        lk_nid::GET_PROCESS_TIME => libkernel::get_process_time(ctx, st),
        lk_nid::GET_PROCESS_TIME_WIDE => libkernel::get_process_time_wide(ctx, st),
        lk_nid::EXIT_PROCESS => {
            // r0 (exit code) is left as the guest set it; any exit is a clean stop.
            libkernel::trace_exit(ctx, st);
            SvcOutcome::Halt
        }

        // --- threadmgr: delay, exit, process id --------------------------------
        // A real timed sleep: parks under the preemptive scheduler (see the handler).
        // ...CB is the same sleep with callback delivery; see `WAIT_SEMA_CB` above.
        tm_nid::DELAY_THREAD | tm_nid::DELAY_THREAD_CB => threadmgr::delay_thread(ctx, st),
        // A thread ending itself: just this thread under the preemptive scheduler;
        // a whole-run stop in single-thread-of-control bring-up (only main reaches
        // here there - workers return normally instead).
        tm_nid::EXIT_THREAD | tm_nid::EXIT_DELETE_THREAD => {
            if st.is_preemptive() {
                threadmgr::exit_thread(ctx, st)
            } else {
                SvcOutcome::Halt
            }
        }
        tm_nid::REGISTER_THREAD_EVENT_HANDLER => threadmgr::register_thread_event_handler(ctx, st),
        at_nid::ADD_AND_GET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::AddAndGet, 16),
        at_nid::ADD_AND_GET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::AddAndGet, 32),
        at_nid::ADD_AND_GET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::AddAndGet, 8),
        at_nid::ADD_UNLESS_16 => libkernel::atomic(ctx, libkernel::AtomicOp::AddUnless, 16),
        at_nid::ADD_UNLESS_32 => libkernel::atomic(ctx, libkernel::AtomicOp::AddUnless, 32),
        at_nid::ADD_UNLESS_8 => libkernel::atomic(ctx, libkernel::AtomicOp::AddUnless, 8),
        at_nid::AND_AND_GET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::AndAndGet, 16),
        at_nid::AND_AND_GET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::AndAndGet, 32),
        at_nid::AND_AND_GET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::AndAndGet, 8),
        at_nid::CLEAR_AND_GET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::ClearAndGet, 16),
        at_nid::CLEAR_AND_GET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::ClearAndGet, 32),
        at_nid::CLEAR_AND_GET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::ClearAndGet, 8),
        at_nid::CLEAR_MASK_16 => libkernel::atomic(ctx, libkernel::AtomicOp::ClearMask, 16),
        at_nid::CLEAR_MASK_32 => libkernel::atomic(ctx, libkernel::AtomicOp::ClearMask, 32),
        at_nid::CLEAR_MASK_8 => libkernel::atomic(ctx, libkernel::AtomicOp::ClearMask, 8),
        at_nid::COMPARE_AND_SET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::CompareAndSet, 16),
        at_nid::COMPARE_AND_SET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::CompareAndSet, 32),
        at_nid::COMPARE_AND_SET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::CompareAndSet, 8),
        at_nid::GET_AND_ADD_16 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndAdd, 16),
        at_nid::GET_AND_ADD_32 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndAdd, 32),
        at_nid::GET_AND_ADD_8 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndAdd, 8),
        at_nid::GET_AND_AND_16 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndAnd, 16),
        at_nid::GET_AND_AND_32 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndAnd, 32),
        at_nid::GET_AND_AND_8 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndAnd, 8),
        at_nid::GET_AND_CLEAR_16 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndClear, 16),
        at_nid::GET_AND_CLEAR_32 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndClear, 32),
        at_nid::GET_AND_CLEAR_8 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndClear, 8),
        at_nid::GET_AND_OR_16 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndOr, 16),
        at_nid::GET_AND_OR_32 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndOr, 32),
        at_nid::GET_AND_OR_8 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndOr, 8),
        at_nid::GET_AND_SET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndSet, 16),
        at_nid::GET_AND_SET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndSet, 32),
        at_nid::GET_AND_SET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndSet, 8),
        at_nid::GET_AND_SUB_16 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndSub, 16),
        at_nid::GET_AND_SUB_32 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndSub, 32),
        at_nid::GET_AND_SUB_8 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndSub, 8),
        at_nid::GET_AND_XOR_16 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndXor, 16),
        at_nid::GET_AND_XOR_32 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndXor, 32),
        at_nid::GET_AND_XOR_8 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndXor, 8),
        at_nid::OR_AND_GET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::OrAndGet, 16),
        at_nid::OR_AND_GET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::OrAndGet, 32),
        at_nid::OR_AND_GET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::OrAndGet, 8),
        at_nid::SET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::Set, 16),
        at_nid::SET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::Set, 32),
        at_nid::SET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::Set, 8),
        at_nid::SUB_AND_GET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::SubAndGet, 16),
        at_nid::SUB_AND_GET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::SubAndGet, 32),
        at_nid::SUB_AND_GET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::SubAndGet, 8),
        at_nid::XOR_AND_GET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::XorAndGet, 16),
        at_nid::XOR_AND_GET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::XorAndGet, 32),
        at_nid::XOR_AND_GET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::XorAndGet, 8),
        tm_nid::UNREGISTER_THREAD_EVENT_HANDLER => cont!(threadmgr::unregister_thread_event_handler(ctx, st)),
        tm_nid::DELETE_THREAD => cont!(threadmgr::delete_thread(ctx, st)),
        tm_nid::GET_PROCESS_ID => cont!(threadmgr::get_process_id(ctx, st)),
        tm_nid::GET_THREAD_CURRENT_PRIORITY | tm_nid::GET_THREAD_CURRENT_PRIORITY_LIBKERNEL => {
            cont!(threadmgr::get_thread_current_priority(ctx, st))
        }
        tm_nid::CHANGE_THREAD_CPU_AFFINITY_MASK => {
            cont!(threadmgr::change_thread_cpu_affinity_mask(ctx, st))
        }
        tm_nid::GET_THREAD_CPU_AFFINITY_MASK | tm_nid::GET_THREAD_CPU_AFFINITY_MASK2 => {
            cont!(threadmgr::get_thread_cpu_affinity_mask(ctx, st))
        }
        // Closing a semaphore invalidates its id, same as deleting it in this model.
        tm_nid::CLOSE_SEMA | tm_nid::CLOSE_EVENT_FLAG => cont!(sync::delete_object(ctx, st)),
        tm_nid::CHANGE_THREAD_VFP_EXCEPTION => cont!(threadmgr::change_thread_vfp_exception(ctx, st)),
        sync_nid::CREATE_SIMPLE_EVENT => cont!(sync::create_simple_event(ctx, st)),
        sync_nid::DELETE_SIMPLE_EVENT => cont!(sync::delete_simple_event(ctx, st)),
        sync_nid::SET_EVENT => cont!(sync::set_event(ctx, st)),
        sync_nid::WAIT_EVENT | sync_nid::WAIT_EVENT_CB => sync::wait_event(ctx, st),
        tm_nid::CHECK_CALLBACK => threadmgr::check_callback(ctx, st),
        tm_nid::CREATE_CALLBACK => cont!(threadmgr::create_callback(ctx, st)),
        tm_nid::CLEAR_EVENT => cont!(sync::clear_event(ctx, st)),
        tm_nid::DELETE_CALLBACK => cont!(threadmgr::delete_callback(ctx, st)),
        tm_nid::NOTIFY_CALLBACK => cont!(threadmgr::notify_callback(ctx, st)),
        tm_nid::CANCEL_CALLBACK => cont!(threadmgr::cancel_callback(ctx, st)),
        tm_nid::GET_CALLBACK_COUNT => cont!(threadmgr::get_callback_count(ctx, st)),
        display_nid::REGISTER_VBLANK_START_CALLBACK => {
            let uid = ctx.arg(0) as i32;
            ctx.ret(threadmgr::vblank_start_callback_raw(st, uid, true) as u32);
            SvcOutcome::Continue
        }
        display_nid::UNREGISTER_VBLANK_START_CALLBACK => {
            let uid = ctx.arg(0) as i32;
            ctx.ret(threadmgr::vblank_start_callback_raw(st, uid, false) as u32);
            SvcOutcome::Continue
        }

        // --- net: BSD sockets, modelled OFFLINE (see `vita::net`) ---------------
        // --- SceMotion: a device AT REST, flat. The two sampling switches are real
        // state because the getter reads them back; the poses are what "at rest" is.
        sv_nid::MOTION_GET_SENSOR_STATE => cont!(services::motion_get_sensor_state(ctx, st)),
        sv_nid::MOTION_GET_MAGNETOMETER_STATE => {
            cont!(services::motion_get_magnetometer_state(ctx, st))
        }
        sv_nid::MOTION_MAGNETOMETER_ON => cont!(services::motion_magnetometer_set(ctx, st, true)),
        sv_nid::MOTION_MAGNETOMETER_OFF => cont!(services::motion_magnetometer_set(ctx, st, false)),
        sv_nid::MOTION_RESET => cont!(services::motion_reset(ctx, st)),
        sv_nid::MOTION_SET_ANGLE_THRESHOLD => cont!(services::motion_set_angle_threshold(ctx, st)),
        sv_nid::MOTION_GET_ANGLE_THRESHOLD => cont!(services::motion_get_angle_threshold(ctx, st)),
        sv_nid::APP_MGR_GET_BUDGET_INFO => cont!(services::app_mgr_get_budget_info(ctx, st)),
        sv_nid::SHARED_FB_OPEN => cont!(services::shared_fb_open(ctx, st)),
        sv_nid::SHARED_FB_BEGIN | sv_nid::SHARED_FB_GET_INFO => cont!(services::shared_fb_info(ctx, st)),
        // The shared framebuffer's End IS the title's present: it is what
        // `sceGxmDisplayQueueAddEntry` is to a title that owns its buffers, so it
        // closes the frame the same way (the scheduler's frame boundary, the clock's
        // per-frame top-up, the input script's frame count). Without it a SceSharedFb title
        // never flips: it runs unpaced, and a frame-bounded run never ends.
        sv_nid::SHARED_FB_END => {
            services::shared_fb_end(ctx, st);
            SvcOutcome::Flip
        }
        sv_nid::SHARED_FB_CLOSE => cont!(services::shared_fb_close(ctx, st)),
        sv_nid::POWER_SET_ARM_CLOCK => cont!(services::power_set_clock(ctx, st, 0)),
        sv_nid::POWER_SET_BUS_CLOCK => cont!(services::power_set_clock(ctx, st, 1)),
        sv_nid::POWER_SET_GPU_CLOCK => cont!(services::power_set_clock(ctx, st, 2)),
        sv_nid::POWER_SET_GPU_XBAR_CLOCK => cont!(services::power_set_clock(ctx, st, 3)),
        sv_nid::POWER_GET_ARM_CLOCK => cont!(services::power_get_clock(ctx, st, 0)),
        sv_nid::POWER_IS_POWER_ONLINE | sv_nid::POWER_IS_BATTERY_EXIST => {
            cont!(services::power_state(ctx, services::POWER_YES))
        }
        sv_nid::POWER_IS_BATTERY_CHARGING | sv_nid::POWER_IS_LOW_BATTERY | sv_nid::POWER_IS_SUSPEND_REQUIRED => {
            cont!(services::power_state(ctx, services::POWER_NO))
        }
        sv_nid::POWER_GET_BATTERY_LIFE_PERCENT => cont!(services::power_state(ctx, services::POWER_FULL_PERCENT)),
        sv_nid::POWER_SET_USING_WIRELESS => cont!(services::power_using_wireless(ctx, st, true)),
        sv_nid::POWER_GET_USING_WIRELESS => cont!(services::power_using_wireless(ctx, st, false)),
        sv_nid::POWER_GET_BUS_CLOCK => cont!(services::power_get_clock(ctx, st, 1)),
        sv_nid::POWER_GET_GPU_CLOCK => cont!(services::power_get_clock(ctx, st, 2)),
        sv_nid::POWER_GET_GPU_XBAR_CLOCK => cont!(services::power_get_clock(ctx, st, 3)),

        // --- SceLibXml (DOM): a real parser over a host-side node arena. See
        // `sce_xml` for how the C++ object layouts were established and why the
        // node ids are global.
        xml_nid::MEM_ALLOCATOR_CTOR => cont!(sce_xml::mem_allocator_ctor(ctx, st)),
        xml_nid::MEM_ALLOCATOR_DTOR => cont!(sce_xml::mem_allocator_dtor(ctx, st)),
        xml_nid::INITIALIZER_CTOR => cont!(sce_xml::initializer_ctor(ctx, st)),
        xml_nid::INITIALIZER_DTOR => cont!(sce_xml::initializer_dtor(ctx, st)),
        xml_nid::INITIALIZER_INITIALIZE => cont!(sce_xml::initializer_initialize(ctx, st)),
        xml_nid::BUILDER_CTOR => cont!(sce_xml::builder_ctor(ctx, st)),
        xml_nid::BUILDER_DTOR => cont!(sce_xml::builder_dtor(ctx, st)),
        xml_nid::BUILDER_INITIALIZE => cont!(sce_xml::builder_initialize(ctx, st)),
        xml_nid::BUILDER_GET_DOCUMENT => cont!(sce_xml::builder_get_document(ctx, st)),
        // The three parser switches share one body; see there for what each would have
        // changed and why none of them changes anything here.
        xml_nid::BUILDER_SET_RESOLVE_ENTITY
        | xml_nid::BUILDER_SET_SKIP_IGNORABLE_TEXT
        | xml_nid::BUILDER_SET_SKIP_IGNORABLE_WHITESPACE => {
            cont!(sce_xml::builder_set_flag(ctx, st))
        }
        xml_nid::BUILDER_PARSE => cont!(sce_xml::builder_parse(ctx, st)),
        xml_nid::DOCUMENT_DTOR => cont!(sce_xml::document_dtor(ctx, st)),
        xml_nid::DOCUMENT_GET_ROOT => cont!(sce_xml::document_get_root(ctx, st)),
        xml_nid::DOCUMENT_GET_FIRST_CHILD => cont!(sce_xml::document_get_first_child(ctx, st)),
        xml_nid::DOCUMENT_GET_SIBLING => cont!(sce_xml::document_get_sibling(ctx, st)),
        xml_nid::DOCUMENT_GET_FIRST_ATTR => cont!(sce_xml::document_get_first_attr(ctx, st)),
        xml_nid::DOCUMENT_GET_NODE_NAME => cont!(sce_xml::document_get_node_name(ctx, st)),
        xml_nid::DOCUMENT_GET_NODE_TYPE => cont!(sce_xml::document_get_node_type(ctx, st)),
        xml_nid::DOCUMENT_GET_TEXT => cont!(sce_xml::document_get_text(ctx, st)),
        xml_nid::NODE_CTOR => cont!(sce_xml::node_ctor(ctx, st)),
        xml_nid::NODE_DTOR => cont!(sce_xml::node_dtor(ctx, st)),
        xml_nid::NODE_GET_NODE_NAME => cont!(sce_xml::node_get_node_name(ctx, st)),
        xml_nid::NODE_GET_NODE_VALUE => cont!(sce_xml::node_get_node_value(ctx, st)),
        xml_nid::STRING_CTOR => cont!(sce_xml::string_ctor(ctx, st)),

        // --- ScePgf: the PSP-compatible font API, on the same engine as ScePvf.
        pgf_nid::NEW_LIB => cont!(pgf::new_lib(ctx, st)),
        pgf_nid::DONE_LIB => cont!(pgf::done_lib(ctx, st)),
        pgf_nid::OPEN => cont!(pgf::open(ctx, st)),
        pgf_nid::OPEN_USER_MEMORY => cont!(pgf::open_user_memory(ctx, st)),
        pgf_nid::OPEN_USER_FILE => cont!(pgf::open_user_file(ctx, st)),
        pgf_nid::FIND_OPTIMUM_FONT | pvf_nid::FIND_OPTIMUM_FONT => cont!(pgf::find_optimum_font(ctx, st)),
        pgf_nid::CLOSE => cont!(pgf::close(ctx, st)),
        pgf_nid::GET_CHAR_INFO => cont!(pgf::get_char_info(ctx, st)),
        pgf_nid::GET_FONT_INFO => cont!(pgf::get_font_info(ctx, st)),
        pgf_nid::GET_CHAR_GLYPH_IMAGE => cont!(pgf::get_char_glyph_image(ctx, st)),

        // --- SceAudioIn: the microphone, muted. `Input` PARKS for the grain it
        // reports, so a capture loop runs at the input's rate instead of spinning.
        audioin_nid::OPEN_PORT => cont!(audioin::in_open_port(ctx, st)),
        audioin_nid::RELEASE_PORT => cont!(audioin::in_release_port(ctx, st)),
        audioin_nid::INPUT => audioin::in_input(ctx, st),
        audioin_nid::GET_ADOPT => cont!(audioin::in_get_adopt(ctx, st)),
        audioin_nid::GET_STATUS => cont!(audioin::in_get_status(ctx, st)),

        // --- SceLiveAreaUtil: the gate the title's own package declares. -----------
        livearea_nid::GET_FRAME_REVISION => cont!(livearea::get_frame_revision(ctx, st)),
        livearea_nid::GET_FRAME_USER_DATA => cont!(livearea::get_frame_user_data(ctx, st)),

        // --- SceIme: the on-screen keyboard, typed from the host's keyboard (see `ime`). ----
        ime_nid::OPEN => cont!(ime::open(ctx, st)),
        ime_nid::UPDATE => cont!(ime::update(ctx, st)),
        ime_nid::CLOSE => cont!(ime::close(ctx, st)),
        ime_nid::SET_TEXT => cont!(ime::set_text(ctx, st)),
        ime_nid::SET_CARET => cont!(ime::set_caret(ctx, st)),
        ime_nid::SET_PREEDIT_GEOMETRY => cont!(ime::set_preedit_geometry(ctx, st)),
        // --- NpCommon / NpBasic / NpCommerce2 / Lookup / WordFilter / Near (see `np`). --------
        np_nid::NP_CMP_NP_ID => cont!(np::cmp_np_id(ctx, st)),
        np_nid::NP_SET_PLATFORM_TYPE => cont!(np::set_platform_type(ctx, st)),
        np_nid::NP_BASIC_GET_BLOCK_LIST_ENTRY_COUNT => cont!(np::basic_get_block_list_entry_count(ctx, st)),
        np_nid::NP_BASIC_GET_BLOCK_LIST_ENTRIES => cont!(np::basic_get_block_list_entries(ctx, st)),
        np_nid::NP_BASIC_GET_GAME_PRESENCE_OF_FRIEND => cont!(np::basic_get_game_presence_of_friend(ctx, st)),
        np_nid::NP_COMMERCE2_ABORT_REQ => cont!(np::commerce2_abort_req(ctx, st)),
        np_nid::NP_COMMERCE2_DESTROY_GET_PRODUCT_INFO_LIST_RESULT => {
            cont!(np::commerce2_destroy_product_info_list_result(ctx, st))
        }
        np_nid::NP_COMMERCE2_SHOW_PS_STORE_ICON => cont!(np::commerce2_show_ps_store_icon(ctx, st)),
        np_nid::NP_COMMERCE2_HIDE_PS_STORE_ICON => cont!(np::commerce2_hide_ps_store_icon(ctx, st)),
        sv_nid::NP_LOOKUP_INIT => cont!(np::community_init(ctx, st, np::Service::Lookup)),
        sv_nid::NP_LOOKUP_TERM => cont!(np::community_term(ctx, st, np::Service::Lookup)),
        sv_nid::NP_LOOKUP_CREATE_TITLE_CTX => cont!(np::community_create_ctx(ctx, st, np::Service::Lookup)),
        sv_nid::NP_LOOKUP_DELETE_TITLE_CTX => cont!(np::community_delete_ctx(ctx, st, np::Service::Lookup)),
        sv_nid::NP_LOOKUP_CREATE_REQUEST => cont!(np::community_create_req(ctx, st, np::Service::Lookup)),
        sv_nid::NP_LOOKUP_DELETE_REQUEST => cont!(np::community_delete_req(ctx, st, np::Service::Lookup)),
        np_nid::NP_LOOKUP_ABORT_REQUEST => cont!(np::community_abort_req(ctx, st, np::Service::Lookup)),
        np_nid::NP_LOOKUP_NP_ID | np_nid::NP_LOOKUP_USER_PROFILE => {
            cont!(np::community_sync_op(ctx, st, np::Service::Lookup))
        }
        sv_nid::NP_LOOKUP_NP_ID_ASYNC | sv_nid::NP_LOOKUP_USER_PROFILE_ASYNC => {
            cont!(np::community_async_op(ctx, st, np::Service::Lookup))
        }
        sv_nid::NP_LOOKUP_POLL_ASYNC | np_nid::NP_LOOKUP_WAIT_ASYNC => {
            cont!(np::community_completion(ctx, st, np::Service::Lookup))
        }
        np_nid::NP_WORD_FILTER_INIT => cont!(np::community_init(ctx, st, np::Service::WordFilter)),
        np_nid::NP_WORD_FILTER_TERM => cont!(np::community_term(ctx, st, np::Service::WordFilter)),
        np_nid::NP_WORD_FILTER_CREATE_TITLE_CTX => cont!(np::community_create_ctx(ctx, st, np::Service::WordFilter)),
        np_nid::NP_WORD_FILTER_DELETE_TITLE_CTX => cont!(np::community_delete_ctx(ctx, st, np::Service::WordFilter)),
        np_nid::NP_WORD_FILTER_CREATE_REQUEST => cont!(np::community_create_req(ctx, st, np::Service::WordFilter)),
        np_nid::NP_WORD_FILTER_DELETE_REQUEST => cont!(np::community_delete_req(ctx, st, np::Service::WordFilter)),
        np_nid::NP_WORD_FILTER_ABORT_REQUEST => cont!(np::community_abort_req(ctx, st, np::Service::WordFilter)),
        np_nid::NP_WORD_FILTER_SANITIZE_COMMENT_ASYNC => {
            cont!(np::community_async_op(ctx, st, np::Service::WordFilter))
        }
        np_nid::NP_WORD_FILTER_POLL_ASYNC => cont!(np::community_completion(ctx, st, np::Service::WordFilter)),
        np_nid::NEAR_INITIALIZE => cont!(np::near_initialize(ctx, st)),
        np_nid::NEAR_FINALIZE => cont!(np::near_finalize(ctx, st)),
        np_nid::NEAR_REFRESH => cont!(np::near_refresh(ctx, st)),
        np_nid::NEAR_SET_GIFT => cont!(np::near_set_gift(ctx, st)),
        np_nid::NEAR_GET_GIFT => cont!(np::near_get_gift(ctx, st)),
        np_nid::NEAR_DELETE_GIFT => cont!(np::near_delete_gift(ctx, st)),
        np_nid::NEAR_GET_DISCOVERED_GIFTS | np_nid::NEAR_GET_NEIGHBORS => cont!(np::near_empty_list(ctx, st)),
        np_nid::NEAR_GET_DISCOVERED_GIFT_INFO
        | np_nid::NEAR_GET_DISCOVERED_GIFT_SENDER
        | np_nid::NEAR_GET_DISCOVERED_GIFT_STATUS
        | np_nid::NEAR_OPEN_DISCOVERED_GIFT_IMAGE
        | np_nid::NEAR_READ_DISCOVERED_GIFT_IMAGE
        | np_nid::NEAR_CLOSE_DISCOVERED_GIFT_IMAGE
        | np_nid::NEAR_OPEN_RECEIVED_GIFT_DATA
        | np_nid::NEAR_READ_RECEIVED_GIFT_DATA
        | np_nid::NEAR_CLOSE_RECEIVED_GIFT_DATA => cont!(np::near_no_such_gift(ctx, st)),
        np_nid::NEAR_CONVERT_DISCOVERED_GIFT_PARAM => cont!(np::near_convert_discovered_gift_param(ctx, st)),
        np_nid::NEAR_DELETE_DISCOVERED_GIFT => cont!(np::near_delete_discovered_gift(ctx, st)),
        np_nid::NEAR_FINALIZE_AND_LAUNCH_NEAR_APP | np_nid::NEAR_LAUNCH_NEAR_APP_FOR_UPDATE => {
            cont!(np::near_finalize_and_launch(ctx, st))
        }

        // --- SceHttp, offline: a real local object graph, and one call that reports
        // the link being down. See `http` for why the send is the one that fails.
        http_nid::CREATE_TEMPLATE => cont!(http::create_template(ctx, st)),
        http_nid::DELETE_TEMPLATE => cont!(http::delete_template(ctx, st)),
        http_nid::CREATE_CONNECTION_WITH_URL => cont!(http::create_connection_with_url(ctx, st)),
        http_nid::CREATE_CONNECTION => cont!(http::create_connection(ctx, st)),
        http_nid::CREATE_REQUEST => cont!(http::create_request(ctx, st)),
        http_nid::SET_AUTH_INFO_CALLBACK | http_nid::SET_REDIRECT_CALLBACK => cont!(http::set_response_callback(ctx, st)),
        http_nid::GET_ALL_RESPONSE_HEADERS => cont!(http::get_all_response_headers(ctx, st)),
        http_nid::PARSE_RESPONSE_HEADER => cont!(http::parse_response_header(ctx, st)),
        http_nid::URI_BUILD => cont!(http::uri_build(ctx, st)),
        http_nid::DELETE_CONNECTION => cont!(http::delete_connection(ctx, st)),
        http_nid::CREATE_REQUEST_WITH_URL => cont!(http::create_request_with_url(ctx, st)),
        http_nid::CREATE_REQUEST_WITH_URL2 => cont!(http::create_request_with_url2(ctx, st)),
        http_nid::CREATE_REQUEST2 => cont!(http::create_request2(ctx, st)),
        http_nid::DELETE_REQUEST => cont!(http::delete_request(ctx, st)),
        // The timeout slot is named by the ARM, not read from the guest: the three NIDs
        // differ only in which of the three values they set.
        http_nid::SET_CONNECT_TIMEOUT => cont!(http::set_timeout(ctx, st, 0)),
        http_nid::SET_SEND_TIMEOUT => cont!(http::set_timeout(ctx, st, 1)),
        http_nid::SET_RECV_TIMEOUT => cont!(http::set_timeout(ctx, st, 2)),
        // `sceHttpSetResolveRetry(id, int retry)` records a count in the same slot table.
        http_nid::SET_RESOLVE_TIMEOUT => cont!(http::set_timeout(ctx, st, 3)),
        http_nid::SET_RESOLVE_RETRY => cont!(http::set_timeout(ctx, st, 4)),
        http_nid::SET_REQUEST_CONTENT_LENGTH => cont!(http::set_request_content_length(ctx, st)),
        http_nid::URI_ESCAPE => cont!(http::uri_escape(ctx, st)),
        http_nid::ADD_REQUEST_HEADER => cont!(http::add_request_header(ctx, st)),
        http_nid::REMOVE_REQUEST_HEADER => cont!(http::remove_request_header(ctx, st)),
        http_nid::SEND_REQUEST => cont!(http::send_request(ctx, st)),
        http_nid::ABORT_REQUEST => cont!(http::abort_request(ctx, st)),
        http_nid::GET_STATUS_CODE => cont!(http::get_status_code(ctx, st)),
        http_nid::GET_RESPONSE_CONTENT_LENGTH => cont!(http::get_response_content_length(ctx, st)),
        http_nid::READ_DATA => cont!(http::read_data(ctx, st)),
        sv_nid::HTTP_INIT => cont!(http::http_init(ctx, st)),
        sv_nid::HTTP_TERM => cont!(http::http_term(ctx, st)),
        http_nid::GET_MEMORY_POOL_STATS => cont!(http::get_memory_pool_stats(ctx, st)),
        sv_nid::SSL_INIT => cont!(http::ssl_init(ctx, st)),
        sv_nid::SSL_TERM => cont!(http::ssl_term(ctx, st)),
        http_nid::SSL_GET_MEMORY_POOL_STATS => cont!(http::ssl_get_memory_pool_stats(ctx, st)),
        http_nid::SSL_LOAD_CERT => cont!(http::ssl_load_cert(ctx, st)),
        http_nid::SSL_SET_SSL_CALLBACK => cont!(http::ssl_set_ssl_callback(ctx, st)),
        http_nid::SSL_GET_SSL_ERROR => cont!(http::ssl_get_ssl_error(ctx, st)),
        http_nid::SSL_UNLOAD_CERT => cont!(http::ssl_unload_cert(ctx, st)),
        http_nid::SSL_ENABLE_OPTION => cont!(http::ssl_set_option(ctx, st, true)),
        http_nid::SSL_DISABLE_OPTION => cont!(http::ssl_set_option(ctx, st, false)),
        http_nid::GET_LAST_ERRNO => cont!(http::get_last_errno(ctx, st)),
        http_nid::SET_COOKIE_ENABLED => cont!(http::set_switch(ctx, st, HttpSwitch::Cookies)),
        http_nid::GET_COOKIE_ENABLED => cont!(http::get_switch(ctx, st, HttpSwitch::Cookies)),
        http_nid::SET_AUTH_ENABLED => cont!(http::set_switch(ctx, st, HttpSwitch::Auth)),
        http_nid::GET_AUTH_ENABLED => cont!(http::get_switch(ctx, st, HttpSwitch::Auth)),
        http_nid::SET_AUTO_REDIRECT => cont!(http::set_switch(ctx, st, HttpSwitch::AutoRedirect)),
        http_nid::GET_AUTO_REDIRECT => cont!(http::get_switch(ctx, st, HttpSwitch::AutoRedirect)),
        http_nid::SET_COOKIE_RECV_CALLBACK => cont!(http::set_cookie_recv_callback(ctx, st)),
        http_nid::GET_COOKIE => cont!(http::get_cookie(ctx, st)),

        net_nid::SOCKET => cont!(net::socket(ctx, st)),
        net_nid::SOCKET_CLOSE => cont!(net::socket_close(ctx, st)),
        net_nid::BIND => cont!(net::bind(ctx, st)),
        net_nid::LISTEN => cont!(net::listen(ctx, st)),
        net_nid::ACCEPT => cont!(net::accept(ctx, st)),
        net_nid::CONNECT => cont!(net::connect(ctx, st)),
        net_nid::SEND | net_nid::SENDTO | net_nid::SENDMSG => cont!(net::send(ctx, st)),
        net_nid::RECV | net_nid::RECVFROM => cont!(net::recv(ctx, st)),
        net_nid::SHUTDOWN => cont!(net::shutdown(ctx, st)),
        net_nid::GETSOCKNAME => cont!(net::getsockname(ctx, st)),
        net_nid::GETPEERNAME => cont!(net::getpeername(ctx, st)),
        net_nid::SETSOCKOPT => cont!(net::setsockopt(ctx, st)),
        net_nid::GETSOCKOPT => cont!(net::getsockopt(ctx, st)),
        net_nid::GET_SOCK_INFO => cont!(net::get_sock_info(ctx, st)),
        net_nid::SHOW_NETSTAT => cont!(net::show_netstat(ctx, st)),
        net_nid::SHOW_IFCONFIG => cont!(net::show_ifconfig(ctx, st)),
        net_nid::SHOW_ROUTE => cont!(net::show_route(ctx, st)),
        sv_nid::NET_INIT => cont!(net::net_init(ctx, st)),
        sv_nid::NET_TERM => cont!(net::net_term(ctx, st)),
        net_nid::GET_STATISTICS_INFO => cont!(net::get_statistics_info(ctx, st)),
        // SceLibRudp: local objects real, the network step reporting there is none - see
        // `vita::net`'s RUDP section.
        rudp_nid::INIT => cont!(net::rudp_init(ctx, st)),
        rudp_nid::END => cont!(net::rudp_end(ctx, st)),
        rudp_nid::ENABLE_INTERNAL_IO_THREAD => cont!(net::rudp_enable_internal_io_thread(ctx, st)),
        rudp_nid::SET_EVENT_HANDLER => cont!(net::rudp_set_event_handler(ctx, st)),
        rudp_nid::SET_OPTION => cont!(net::rudp_set_option(ctx, st)),
        rudp_nid::GET_OPTION => cont!(net::rudp_get_option(ctx, st)),
        rudp_nid::CREATE_CONTEXT => cont!(net::rudp_create_context(ctx, st)),
        rudp_nid::BIND => cont!(net::rudp_bind(ctx, st)),
        rudp_nid::INITIATE | rudp_nid::ACTIVATE => cont!(net::rudp_connect(ctx, st)),
        rudp_nid::TERMINATE => cont!(net::rudp_terminate(ctx, st)),
        rudp_nid::GET_CONTEXT_STATUS => cont!(net::rudp_get_context_status(ctx, st)),
        rudp_nid::GET_STATUS => cont!(net::rudp_get_status(ctx, st)),
        rudp_nid::GET_SIZE_READABLE | rudp_nid::GET_SIZE_WRITABLE => cont!(net::rudp_get_size(ctx, st)),
        rudp_nid::READ => cont!(net::rudp_read(ctx, st)),
        rudp_nid::WRITE => cont!(net::rudp_write(ctx, st)),
        rudp_nid::FLUSH => cont!(net::rudp_flush(ctx, st)),
        rudp_nid::PROCESS_EVENTS => cont!(net::rudp_process_events(ctx, st)),
        rudp_nid::NET_RECEIVED => cont!(net::rudp_net_received(ctx, st)),
        rudp_nid::POLL_CREATE => cont!(net::rudp_poll_create(ctx, st)),
        rudp_nid::POLL_DESTROY => cont!(net::rudp_poll_destroy(ctx, st)),
        rudp_nid::POLL_CONTROL => cont!(net::rudp_poll_control(ctx, st)),
        rudp_nid::POLL_WAIT => net::rudp_poll_wait(ctx, st),
        net_nid::HTONL | net_nid::NTOHL => cont!(net::swap32(ctx, st)),
        net_nid::HTONS | net_nid::NTOHS => cont!(net::swap16(ctx, st)),
        net_nid::INET_PTON => cont!(net::inet_pton(ctx, st)),
        net_nid::INET_NTOP => cont!(net::inet_ntop(ctx, st)),
        net_nid::ERRNO_LOC => cont!(net::errno_loc(ctx, st)),
        net_nid::RESOLVER_CREATE => cont!(net::resolver_create(ctx, st)),
        net_nid::RESOLVER_DESTROY => cont!(net::resolver_destroy(ctx, st)),
        net_nid::RESOLVER_ABORT => cont!(net::resolver_abort(ctx, st)),
        net_nid::RESOLVER_START_NTOA | net_nid::RESOLVER_START_ATON => {
            cont!(net::resolver_start(ctx, st))
        }
        net_nid::RESOLVER_GET_ERROR => cont!(net::resolver_get_error(ctx, st)),
        net_nid::EPOLL_CREATE => cont!(net::epoll_create(ctx, st)),
        net_nid::EPOLL_DESTROY => cont!(net::epoll_destroy(ctx, st)),
        net_nid::EPOLL_CONTROL => cont!(net::epoll_control(ctx, st)),
        // The `CB` spelling shares the handler: a `CB` wait additionally delivers the
        // calling thread's pending callbacks, and this engine delivers those at host-call
        // boundaries anyway - the same reason the display waits fold their pairs.
        net_nid::EPOLL_WAIT | net_nid::EPOLL_WAIT_CB => net::epoll_wait(ctx, st),
        net_nid::EPOLL_ABORT => cont!(net::epoll_abort(ctx, st)),
        net_nid::SOCKET_ABORT => cont!(net::socket_abort(ctx, st)),

        // --- fiber: cooperative user-level threads -------------------------------
        // Run/Switch/ReturnToThread hand the baton over and PARK the caller, so these
        // return their own outcome rather than going through `cont!`.
        fiber_nid::INITIALIZE_IMPL => cont!(fiber::initialize(ctx, st)),
        fiber_nid::INITIALIZE_WITH_INTERNAL_OPTION_IMPL => {
            cont!(fiber::initialize_with_internal_option(ctx, st))
        }
        fiber_nid::RUN => fiber::run(ctx, st),
        fiber_nid::SWITCH => fiber::switch(ctx, st),
        fiber_nid::ATTACH_CONTEXT_AND_SWITCH => fiber::attach_context_and_switch(ctx, st),
        fiber_nid::RETURN_TO_THREAD => fiber::return_to_thread(ctx, st),
        fiber_nid::GET_SELF => cont!(fiber::get_self(ctx, st)),
        fiber_nid::FINALIZE => cont!(fiber::finalize(ctx, st)),
        fiber_nid::GET_INFO => cont!(fiber::get_info(ctx, st)),

        // --- gxm: graphics ------------------------------------------------------
        gxm_nid::INITIALIZE | gxm_nid::VSH_INITIALIZE => cont!(gxm::initialize(ctx, st)),
        gxm_nid::FINISH => gxm::finish(ctx, st),
        gxm_nid::DISPLAY_QUEUE_FINISH => gxm::display_queue_finish(ctx, st),
        gxm_nid::PAD_HEARTBEAT
        | gxm_nid::PROGRAM_CHECK
        | gxm_nid::DESTROY_CONTEXT
        | gxm_nid::DESTROY_RENDER_TARGET
        | gxm_nid::SYNC_OBJECT_DESTROY => cont!(gxm::ok(ctx)),
        gxm_nid::MAP_MEMORY => cont!(gxm::map_memory(ctx, st)),
        gxm_nid::DEPTH_STENCIL_SURFACE_INIT => cont!(gxm::depth_stencil_surface_init(ctx, st)),
        gxm_nid::DEPTH_STENCIL_SURFACE_INIT_DISABLED => cont!(gxm::depth_stencil_surface_init_disabled(ctx, st)),
        // Drop one reference: after its last, the handle must stop reading as a live program
        // to `...GetProgramRefCount`.
        //
        // >>> NO REFLECTION INVALIDATION HERE. A release gives back the patcher's program
        // >>> OBJECT; the `SceGxmProgram` header the reflection is keyed by stays registered,
        // >>> and only UNREGISTER (below) can make that address mean a different program. This
        // >>> used to clear every reflection table on each release - harmless while the patcher
        // >>> never shared (a title that releases on "the create found an existing program"
        // >>> never released anything), and ~40 whole-table clears a frame once it did.
        gxm_nid::SHADER_PATCHER_RELEASE_VERTEX_PROGRAM
        | gxm_nid::SHADER_PATCHER_RELEASE_FRAGMENT_PROGRAM => {
            st.note_program_released(ctx.arg(1));
            cont!(gxm::ok(ctx))
        }
        gxm_nid::TRANSFER_COPY => cont!(gxm::transfer_copy(ctx)),
        gxm_nid::TRANSFER_DOWNSCALE => cont!(gxm::transfer_downscale(ctx)),
        gxm_nid::TRANSFER_FILL => cont!(gxm::transfer_fill(ctx)),
        gxm_nid::PROGRAM_IS_NATIVE_COLOR_USED => cont!(gxm::program_is_native_color_used(ctx, st)),
        gxm_nid::SHADER_PATCHER_DESTROY
        | gxm_nid::SHADER_PATCHER_UNREGISTER_PROGRAM
        | gxm_nid::SHADER_PATCHER_FORCE_UNREGISTER_PROGRAM => {
            st.invalidate_program_reflection();
            cont!(gxm::ok(ctx))
        }
        gxm_nid::SHADER_PATCHER_GET_VERTEX_PROGRAM_REF_COUNT
        | gxm_nid::SHADER_PATCHER_GET_FRAGMENT_PROGRAM_REF_COUNT => {
            cont!(gxm::shader_patcher_get_program_ref_count(ctx, st))
        }
        // Record the bound fragment program so a draw can reflect its samplers (albedo
        // selection). The direct-draw path binds it here rather than via a precomputed
        // fragment state.
        gxm_nid::SET_FRAGMENT_PROGRAM => cont!(gxm::set_fragment_program(ctx, st)),
        gxm_nid::TERMINATE => {
            ctx.ret(0);
            if st.halt_on_terminate {
                SvcOutcome::Halt
            } else {
                SvcOutcome::Continue
            }
        }
        gxm_nid::MAP_VERTEX_USSE_MEMORY | gxm_nid::MAP_FRAGMENT_USSE_MEMORY => {
            cont!(gxm::map_usse(ctx, st))
        }
        // Split from `SHADER_PATCHER_CREATE`: a shader patcher really is an opaque handle,
        // but a CONTEXT is a guest structure the sticky draw state lives in - see
        // [`gxm::create_context`].
        gxm_nid::CREATE_CONTEXT => gxm::create_context(ctx, st),
        gxm_nid::SHADER_PATCHER_CREATE => cont!(gxm::out_handle(ctx, st, 1)),
        gxm_nid::CREATE_RENDER_TARGET => cont!(gxm::create_render_target(ctx, st)),
        gxm_nid::SYNC_OBJECT_CREATE => cont!(gxm::out_handle(ctx, st, 0)),
        gxm_nid::SHADER_PATCHER_REGISTER_PROGRAM => cont!(gxm::register_program(ctx, st)),
        gxm_nid::SHADER_PATCHER_GET_PROGRAM_FROM_ID => cont!(gxm::get_program_from_id(ctx, st)),
        gxm_nid::SHADER_PATCHER_SET_USER_DATA => cont!(gxm::shader_patcher_set_user_data(ctx, st)),
        gxm_nid::SHADER_PATCHER_GET_USER_DATA => cont!(gxm::shader_patcher_get_user_data(ctx, st)),
        gxm_nid::PROGRAM_IS_FRAG_COLOR_USED => cont!(gxm::program_is_frag_color_used(ctx, st)),
        gxm_nid::PROGRAM_IS_DISCARD_USED => cont!(gxm::program_is_discard_used(ctx, st)),
        gxm_nid::PROGRAM_IS_DEPTH_REPLACE_USED => cont!(gxm::program_is_depth_replace_used(ctx, st)),
        // The one GXM wait with no published prototype - see `gxm::wait_event`. It gives up
        // the CPU rather than returning inline, so it is not in the `ok` group above.
        gxm_nid::WAIT_EVENT => gxm::wait_event(ctx, st),
        gxm_nid::PROGRAM_PARAMETER_GET_RESOURCE_INDEX => cont!(gxm::param_get_resource_index(ctx)),
        gxm_nid::PROGRAM_FIND_PARAMETER_BY_NAME => cont!(gxm::find_parameter(ctx, st)),
        gxm_nid::PROGRAM_GET_PARAMETER_COUNT => cont!(gxm::program_get_parameter_count(ctx)),
        gxm_nid::PROGRAM_GET_PARAMETER => cont!(gxm::program_get_parameter(ctx)),
        gxm_nid::PROGRAM_PARAMETER_GET_CATEGORY => cont!(gxm::param_get_category(ctx)),
        gxm_nid::PROGRAM_PARAMETER_GET_TYPE => cont!(gxm::param_get_type(ctx)),
        gxm_nid::PROGRAM_PARAMETER_IS_SAMPLER_CUBE => cont!(gxm::param_is_sampler_cube(ctx)),
        gxm_nid::CREATE_DEFERRED_CONTEXT => cont!(gxm::create_deferred_context(ctx, st)),
        gxm_nid::DESTROY_DEFERRED_CONTEXT => cont!(gxm::destroy_deferred_context(ctx, st)),
        gxm_nid::BEGIN_COMMAND_LIST => cont!(gxm::begin_command_list(ctx, st)),
        gxm_nid::END_COMMAND_LIST => cont!(gxm::end_command_list(ctx, st)),
        gxm_nid::EXECUTE_COMMAND_LIST => cont!(gxm::execute_command_list(ctx, st)),
        gxm_nid::SET_DEFERRED_CONTEXT_VDM_BUFFER => cont!(gxm::set_deferred_buffer(ctx, st, 0)),
        gxm_nid::SET_DEFERRED_CONTEXT_VERTEX_BUFFER => cont!(gxm::set_deferred_buffer(ctx, st, 1)),
        gxm_nid::SET_DEFERRED_CONTEXT_FRAGMENT_BUFFER => cont!(gxm::set_deferred_buffer(ctx, st, 2)),
        gxm_nid::GET_DEFERRED_CONTEXT_VDM_BUFFER => cont!(gxm::get_deferred_buffer(ctx, st, 0)),
        gxm_nid::GET_DEFERRED_CONTEXT_VERTEX_BUFFER => cont!(gxm::get_deferred_buffer(ctx, st, 1)),
        gxm_nid::GET_DEFERRED_CONTEXT_FRAGMENT_BUFFER => cont!(gxm::get_deferred_buffer(ctx, st, 2)),
        gxm_nid::PUSH_USER_MARKER | gxm_nid::POP_USER_MARKER | gxm_nid::SET_USER_MARKER => {
            cont!(gxm::user_marker(ctx))
        }
        gxm_nid::PROGRAM_PARAMETER_GET_COMPONENT_COUNT => cont!(gxm::param_get_component_count(ctx)),
        gxm_nid::PROGRAM_PARAMETER_GET_CONTAINER_INDEX => cont!(gxm::param_get_container_index(ctx)),
        gxm_nid::PROGRAM_PARAMETER_GET_ARRAY_SIZE => cont!(gxm::param_get_array_size(ctx)),
        gxm_nid::PROGRAM_PARAMETER_IS_REG_FORMAT => cont!(gxm::param_is_reg_format(ctx)),
        gxm_nid::PROGRAM_PARAMETER_GET_INDEX => cont!(gxm::param_get_index(ctx)),
        gxm_nid::PROGRAM_PARAMETER_GET_NAME => cont!(gxm::param_get_name(ctx)),
        gxm_nid::COLOR_SURFACE_INIT => cont!(gxm::color_surface_init(ctx, st)),
        gxm_nid::COLOR_SURFACE_INIT_DISABLED => cont!(gxm::color_surface_init_disabled(ctx, st)),
        gxm_nid::SHADER_PATCHER_CREATE_VERTEX_PROGRAM => cont!(gxm::create_vertex_program(ctx, st)),
        gxm_nid::SHADER_PATCHER_CREATE_FRAGMENT_PROGRAM => cont!(gxm::create_fragment_program(ctx, st)),
        gxm_nid::VERTEX_PROGRAM_GET_PROGRAM => cont!(gxm::vertex_program_get_program(ctx, st)),
        gxm_nid::FRAGMENT_PROGRAM_GET_PROGRAM => cont!(gxm::fragment_program_get_program(ctx, st)),
        gxm_nid::BEGIN_SCENE => cont!(gxm::begin_scene(ctx, st)),
        gxm_nid::BEGIN_SCENE_EX => cont!(gxm::begin_scene_ex(ctx, st)),
        gxm_nid::MID_SCENE_FLUSH => cont!(gxm::mid_scene_flush(ctx, st)),
        gxm_nid::END_SCENE => gxm::end_scene(ctx, st),
        gxm_nid::SET_VERTEX_PROGRAM => cont!(gxm::set_vertex_program(ctx, st)),
        gxm_nid::RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER => cont!(gxm::reserve_vertex_uniforms(ctx, st)),
        gxm_nid::SET_VERTEX_DEFAULT_UNIFORM_BUFFER => {
            let buf = ctx.arg(1);
            st.set_default_uniform_buffer(ctx, crate::host::ProgramStage::Vertex, buf);
            cont!(ctx.ret(0))
        }
        gxm_nid::SET_FRAGMENT_DEFAULT_UNIFORM_BUFFER => {
            let buf = ctx.arg(1);
            st.set_default_uniform_buffer(ctx, crate::host::ProgramStage::Fragment, buf);
            cont!(ctx.ret(0))
        }
        gxm_nid::RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER => cont!(gxm::reserve_fragment_uniforms(ctx, st)),
        gxm_nid::SET_UNIFORM_DATA_F => cont!(gxm::set_uniform_data_f(ctx, st)),
        gxm_nid::SET_VERTEX_STREAM => cont!(gxm::set_vertex_stream(ctx, st)),
        gxm_nid::SET_FRAGMENT_TEXTURE => cont!(gxm::set_fragment_texture(ctx, st)),
        gxm_nid::TEXTURE_INIT_LINEAR => cont!(gxm::texture_init(ctx, st, gxm::TYPE_LINEAR)),
        gxm_nid::TEXTURE_INIT_LINEAR_STRIDED => {
            cont!(gxm::texture_init(ctx, st, gxm::TYPE_LINEAR_STRIDED))
        }
        gxm_nid::TEXTURE_INIT_SWIZZLED => cont!(gxm::texture_init(ctx, st, gxm::TYPE_SWIZZLED)),
        gxm_nid::TEXTURE_INIT_SWIZZLED_ARBITRARY => {
            cont!(gxm::texture_init(ctx, st, gxm::TYPE_SWIZZLED_ARBITRARY))
        }
        gxm_nid::TEXTURE_INIT_TILED => cont!(gxm::texture_init(ctx, st, gxm::TYPE_TILED)),
        gxm_nid::TEXTURE_SET_DATA => cont!(gxm::texture_set_data(ctx, st)),
        gxm_nid::TEXTURE_SET_FORMAT => cont!(gxm::texture_set_format(ctx, st)),
        gxm_nid::TEXTURE_GET_DATA => cont!(gxm::texture_get_data(ctx)),
        gxm_nid::TEXTURE_GET_WIDTH => cont!(gxm::texture_get_dim(ctx, true)),
        gxm_nid::TEXTURE_GET_HEIGHT => cont!(gxm::texture_get_dim(ctx, false)),
        gxm_nid::TEXTURE_GET_FORMAT => cont!(gxm::texture_get_format(ctx, st)),
        // Texture filters: write the min/mag/mip filter into the guest's own control word 0,
        // where the hardware keeps it - so a getter reads it back, a by-value copy of the struct
        // carries it, and the getter can be INLINED into guest code (see `gxm::texword0`).
        gxm_nid::TEXTURE_SET_MIN_FILTER => cont!(gxm::texture_set_min_filter(ctx)),
        gxm_nid::TEXTURE_SET_MAG_FILTER => cont!(gxm::texture_set_mag_filter(ctx)),
        gxm_nid::TEXTURE_SET_MIP_FILTER => cont!(gxm::texture_set_mip_filter(ctx)),
        gxm_nid::TEXTURE_SET_GAMMA_MODE => cont!(gxm::texture_set_gamma_mode(ctx, st)),
        gxm_nid::SET_FRAGMENT_UNIFORM_BUFFER => cont!(gxm::set_uniform_buffer(ctx, "fragment")),
        gxm_nid::SET_VERTEX_UNIFORM_BUFFER => cont!(gxm::set_uniform_buffer(ctx, "vertex")),
        // Texture getters: pure field reads of the guest's control word 0. Every one of these
        // ALSO has an inline form (`gxm::inline_op`), so on a build that inlines its imports the
        // guest never reaches these at all - which is the point, since `GetLodBias` alone was the
        // hottest host call one title makes.
        gxm_nid::TEXTURE_GET_MIPMAP_COUNT => cont!(gxm::texture_get_mipmap_count(ctx, true)),
        gxm_nid::TEXTURE_GET_MIPMAP_COUNT_UNSAFE => cont!(gxm::texture_get_mipmap_count(ctx, false)),
        gxm_nid::TEXTURE_GET_STRIDE => cont!(gxm::texture_get_stride(ctx, st)),
        gxm_nid::TEXTURE_GET_LOD_BIAS => cont!(gxm::texture_get_lod_bias(ctx)),
        gxm_nid::TEXTURE_GET_U_ADDR_MODE_SAFE | gxm_nid::TEXTURE_GET_U_ADDR_MODE => {
            cont!(gxm::texture_get_u_addr_mode(ctx))
        }
        gxm_nid::TEXTURE_GET_V_ADDR_MODE => cont!(gxm::texture_get_v_addr_mode(ctx)),
        gxm_nid::TEXTURE_GET_MIP_FILTER => cont!(gxm::texture_get_mip_filter(ctx)),
        gxm_nid::TEXTURE_GET_V_ADDR_MODE_SAFE => cont!(gxm::texture_get_v_addr_mode(ctx)),
        gxm_nid::TEXTURE_GET_MIN_FILTER => cont!(gxm::texture_get_min_filter(ctx)),
        gxm_nid::TEXTURE_GET_MAG_FILTER => cont!(gxm::texture_get_mag_filter(ctx)),
        gxm_nid::TEXTURE_GET_GAMMA_MODE => cont!(gxm::texture_get_gamma_mode(ctx)),
        gxm_nid::TEXTURE_INIT_CUBE => cont!(gxm::texture_init(ctx, st, gxm::TYPE_CUBE)),
        // Color-surface getters/setters beyond format.
        gxm_nid::COLOR_SURFACE_GET_DATA => cont!(gxm::color_surface_get_data(ctx, st)),
        gxm_nid::COLOR_SURFACE_GET_STRIDE_IN_PIXELS => {
            cont!(gxm::color_surface_get_stride_in_pixels(ctx, st))
        }
        gxm_nid::COLOR_SURFACE_SET_GAMMA_MODE => cont!(gxm::color_surface_set_gamma_mode(ctx, st)),
        // Render-target sizing + GPU notification region + program reflection.
        gxm_nid::GET_RENDER_TARGET_MEM_SIZE => cont!(gxm::get_render_target_mem_size(ctx, st)),
        gxm_nid::GET_NOTIFICATION_REGION => cont!(gxm::get_notification_region(ctx, st)),
        gxm_nid::PROGRAM_GET_DEFAULT_UNIFORM_BUFFER_SIZE => {
            cont!(gxm::program_get_default_uniform_buffer_size(ctx, st))
        }
        gxm_nid::FRAGMENT_PROGRAM_GET_PASS_TYPE => cont!(gxm::fragment_program_get_pass_type(ctx, st)),
        // Precomputed draws: record the bundle, replay it as a draw on DrawPrecomputed.
        gxm_nid::GET_PRECOMPUTED_DRAW_SIZE => cont!(gxm::get_precomputed_draw_size(ctx, st)),
        gxm_nid::PRECOMPUTED_DRAW_INIT => cont!(gxm::precomputed_draw_init(ctx, st)),
        gxm_nid::PRECOMPUTED_DRAW_SET_VERTEX_STREAM => {
            cont!(gxm::precomputed_draw_set_vertex_stream(ctx, st))
        }
        gxm_nid::PRECOMPUTED_DRAW_SET_PARAMS => cont!(gxm::precomputed_draw_set_params(ctx, st)),
        gxm_nid::PRECOMPUTED_DRAW_SET_PARAMS_INSTANCED => {
            cont!(gxm::precomputed_draw_set_params_instanced(ctx, st))
        }
        gxm_nid::DRAW_PRECOMPUTED => cont!(gxm::draw_precomputed(ctx, st)),
        gxm_nid::GET_PRECOMPUTED_VERTEX_STATE_SIZE => cont!(gxm::get_precomputed_vertex_state_size(ctx, st)),
        gxm_nid::GET_PRECOMPUTED_FRAGMENT_STATE_SIZE => cont!(gxm::get_precomputed_fragment_state_size(ctx, st)),
        gxm_nid::PRECOMPUTED_VERTEX_STATE_INIT => cont!(gxm::precomputed_vertex_state_init(ctx, st)),
        gxm_nid::PRECOMPUTED_FRAGMENT_STATE_INIT => cont!(gxm::precomputed_fragment_state_init(ctx, st)),
        gxm_nid::PRECOMPUTED_VERTEX_STATE_SET_DEFAULT_UNIFORM_BUFFER => {
            cont!(gxm::precomputed_vertex_state_set_default_uniform_buffer(ctx, st))
        }
        gxm_nid::PRECOMPUTED_FRAGMENT_STATE_SET_DEFAULT_UNIFORM_BUFFER => {
            cont!(gxm::precomputed_fragment_state_set_default_uniform_buffer(ctx, st))
        }
        gxm_nid::PRECOMPUTED_VERTEX_STATE_GET_DEFAULT_UNIFORM_BUFFER => {
            cont!(gxm::precomputed_vertex_state_get_default_uniform_buffer(ctx, st))
        }
        gxm_nid::PRECOMPUTED_FRAGMENT_STATE_GET_DEFAULT_UNIFORM_BUFFER => {
            cont!(gxm::precomputed_fragment_state_get_default_uniform_buffer(ctx, st))
        }
        gxm_nid::PRECOMPUTED_VERTEX_STATE_SET_TEXTURE => cont!(gxm::precomputed_vertex_state_set_texture(ctx, st)),
        gxm_nid::PRECOMPUTED_FRAGMENT_STATE_SET_TEXTURE => cont!(gxm::precomputed_fragment_state_set_texture(ctx, st)),
        gxm_nid::SET_PRECOMPUTED_VERTEX_STATE => cont!(gxm::set_precomputed_vertex_state(ctx, st)),
        gxm_nid::SET_PRECOMPUTED_FRAGMENT_STATE => cont!(gxm::set_precomputed_fragment_state(ctx, st)),
        gxm_nid::PRECOMPUTED_DRAW_SET_ALL_VERTEX_STREAMS => {
            cont!(gxm::precomputed_draw_set_all_vertex_streams(ctx, st))
        }
        gxm_nid::PRECOMPUTED_FRAGMENT_STATE_SET_ALL_TEXTURES => {
            cont!(gxm::precomputed_fragment_state_set_all_textures(ctx, st))
        }
        gxm_nid::PRECOMPUTED_VERTEX_STATE_SET_ALL_TEXTURES
        | gxm_nid::PRECOMPUTED_VERTEX_STATE_SET_ALL_TEXTURES_16XX => {
            cont!(gxm::precomputed_vertex_state_set_all_textures(ctx, st))
        }
        gxm_nid::PRECOMPUTED_VERTEX_STATE_SET_UNIFORM_BUFFER => {
            cont!(gxm::precomputed_state_set_uniform_buffer(ctx, st, "vertex", false))
        }
        gxm_nid::PRECOMPUTED_FRAGMENT_STATE_SET_UNIFORM_BUFFER => {
            cont!(gxm::precomputed_state_set_uniform_buffer(ctx, st, "fragment", false))
        }
        gxm_nid::PRECOMPUTED_VERTEX_STATE_SET_ALL_UNIFORM_BUFFERS => {
            cont!(gxm::precomputed_state_set_uniform_buffer(ctx, st, "vertex", true))
        }
        gxm_nid::PRECOMPUTED_FRAGMENT_STATE_SET_ALL_UNIFORM_BUFFERS => {
            cont!(gxm::precomputed_state_set_uniform_buffer(ctx, st, "fragment", true))
        }
        // Depth/stencil surface: the published struct is written in place, so a copy of
        // it carries its own state (no address-keyed side table).
        gxm_nid::DEPTH_STENCIL_SURFACE_SET_BACKGROUND_DEPTH => {
            cont!(gxm::depth_stencil_surface_set_background_depth(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_SET_BACKGROUND_STENCIL => {
            cont!(gxm::depth_stencil_surface_set_background_stencil(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_SET_FORCE_LOAD_MODE => {
            cont!(gxm::depth_stencil_surface_set_force_load_mode(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_SET_FORCE_STORE_MODE => {
            cont!(gxm::depth_stencil_surface_set_force_store_mode(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_GET_BACKGROUND_DEPTH => {
            cont!(gxm::depth_stencil_surface_get_background_depth(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_GET_BACKGROUND_MASK => {
            cont!(gxm::depth_stencil_surface_get_background_mask(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_SET_BACKGROUND_MASK => {
            cont!(gxm::depth_stencil_surface_set_background_mask(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_GET_BACKGROUND_STENCIL => {
            cont!(gxm::depth_stencil_surface_get_background_stencil(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_GET_FORCE_LOAD_MODE => {
            cont!(gxm::depth_stencil_surface_get_force_load_mode(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_GET_FORCE_STORE_MODE => {
            cont!(gxm::depth_stencil_surface_get_force_store_mode(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_GET_FORMAT => cont!(gxm::depth_stencil_surface_get_format(ctx, st)),
        gxm_nid::DEPTH_STENCIL_SURFACE_GET_STRIDE_IN_SAMPLES => {
            cont!(gxm::depth_stencil_surface_get_stride_in_samples(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_IS_ENABLED => cont!(gxm::depth_stencil_surface_is_enabled(ctx, st)),
        gxm_nid::SET_BACK_DEPTH_WRITE_ENABLE => cont!(gxm::set_back_depth_write_enable(ctx, st)),
        gxm_nid::SET_BACK_POLYGON_MODE => cont!(gxm::set_back_polygon_mode(ctx, st)),
        gxm_nid::SET_VISIBILITY_BUFFER => cont!(gxm::set_visibility_buffer(ctx, st)),
        gxm_nid::SET_FRONT_VISIBILITY_TEST_ENABLE => cont!(gxm::set_front_visibility_test_enable(ctx, st)),
        gxm_nid::SET_FRONT_VISIBILITY_TEST_INDEX => cont!(gxm::set_front_visibility_test_index(ctx, st)),
        gxm_nid::SET_FRONT_VISIBILITY_TEST_OP => cont!(gxm::set_front_visibility_test_op(ctx, st)),
        gxm_nid::SET_BACK_VISIBILITY_TEST_ENABLE => cont!(gxm::set_back_visibility_test(ctx, st, 0)),
        gxm_nid::SET_BACK_VISIBILITY_TEST_INDEX => cont!(gxm::set_back_visibility_test(ctx, st, 1)),
        gxm_nid::SET_BACK_VISIBILITY_TEST_OP => cont!(gxm::set_back_visibility_test(ctx, st, 2)),
        gxm_nid::UNMAP_MEMORY
        | gxm_nid::UNMAP_VERTEX_USSE_MEMORY
        | gxm_nid::UNMAP_FRAGMENT_USSE_MEMORY => cont!(gxm::unmap_memory(ctx, st)),
        gxm_nid::COLOR_SURFACE_GET_SCALE_MODE => cont!(gxm::color_surface_get_scale_mode(ctx, st)),
        gxm_nid::COLOR_SURFACE_SET_SCALE_MODE => cont!(gxm::color_surface_set_scale_mode(ctx, st)),
        gxm_nid::SET_YUV_PROFILE => cont!(gxm::set_yuv_profile(ctx, st)),
        gxm_nid::COLOR_SURFACE_SET_DATA => cont!(gxm::color_surface_set_data(ctx, st)),
        gxm_nid::PROGRAM_GET_TYPE => cont!(gxm::program_get_type(ctx, st)),
        gxm_nid::PROGRAM_GET_FRAGMENT_PROGRAM_INPUTS => cont!(gxm::program_get_fragment_program_inputs(ctx, st)),
        gxm_nid::PROGRAM_GET_SIZE => cont!(gxm::program_get_size(ctx, st)),
        gxm_nid::PROGRAM_FIND_PARAMETER_BY_SEMANTIC | gxm_nid::PROGRAM_FIND_PARAMETER_BY_SEMANTIC_PUBLIC => {
            cont!(gxm::find_parameter_by_semantic(ctx, st))
        }
        gxm_nid::RENDER_TARGET_GET_DRIVER_MEM_BLOCK => {
            cont!(gxm::render_target_get_driver_mem_block(ctx, st))
        }
        gxm_nid::NOTIFICATION_WAIT => gxm::notification_wait(ctx, st),
        gxm_nid::SET_VERTEX_TEXTURE | gxm_nid::SET_VERTEX_TEXTURE_PUBLIC => cont!(gxm::set_vertex_texture(ctx, st)),
        gxm_nid::SHADER_PATCHER_GET_HOST_MEM_ALLOCATED => cont!(ctx.ret(0)),
        gxm_nid::SHADER_PATCHER_GET_BUFFER_MEM_ALLOCATED
        | gxm_nid::SHADER_PATCHER_GET_VERTEX_USSE_MEM_ALLOCATED
        | gxm_nid::SHADER_PATCHER_GET_FRAGMENT_USSE_MEM_ALLOCATED => cont!(gxm::shader_patcher_get_mem_allocated(ctx)),
        gxm_nid::TRANSFER_FINISH => cont!(gxm::ok(ctx)),
        gxm_nid::TEXTURE_INIT_CUBE_ARBITRARY => {
            cont!(gxm::texture_init(ctx, st, gxm::TYPE_CUBE_ARBITRARY))
        }
        gxm_nid::TEXTURE_SET_PALETTE => cont!(gxm::texture_set_palette(ctx, st)),
        gxm_nid::TEXTURE_GET_PALETTE => cont!(gxm::texture_get_palette(ctx, st)),
        // Fixed-function pipeline state: record into the sticky render state that is
        // snapshotted per draw (see `capture::RenderState`).
        gxm_nid::SET_CULL_MODE => cont!(gxm::set_cull_mode(ctx, st)),
        gxm_nid::SET_TWO_SIDED_ENABLE => cont!(gxm::set_two_sided_enable(ctx, st)),
        gxm_nid::SET_FRONT_DEPTH_FUNC => cont!(gxm::set_front_depth_func(ctx, st)),
        gxm_nid::SET_FRONT_DEPTH_BIAS => cont!(gxm::set_front_depth_bias(ctx, st)),
        gxm_nid::SET_BACK_DEPTH_BIAS => cont!(gxm::set_back_depth_bias(ctx, st)),
        gxm_nid::SET_W_CLAMP_ENABLE => cont!(gxm::set_w_clamp_enable(ctx, st)),
        gxm_nid::SET_W_CLAMP_VALUE => cont!(gxm::set_w_clamp_value(ctx, st)),
        gxm_nid::SET_W_BUFFER_ENABLE => cont!(gxm::set_w_buffer_enable(ctx, st)),
        gxm_nid::SET_BACK_DEPTH_FUNC => cont!(gxm::set_back_depth_func(ctx, st)),
        gxm_nid::SET_FRONT_DEPTH_WRITE_ENABLE => cont!(gxm::set_front_depth_write_enable(ctx, st)),
        gxm_nid::SET_FRONT_FRAGMENT_PROGRAM_ENABLE => {
            cont!(gxm::set_front_fragment_program_enable(ctx, st))
        }
        gxm_nid::SET_BACK_FRAGMENT_PROGRAM_ENABLE => {
            cont!(gxm::set_back_fragment_program_enable(ctx, st))
        }
        gxm_nid::SET_FRONT_POINT_LINE_WIDTH => cont!(gxm::set_front_point_line_width(ctx, st)),
        gxm_nid::SET_FRONT_POLYGON_MODE => cont!(gxm::set_front_polygon_mode(ctx, st)),
        gxm_nid::SET_FRONT_STENCIL_REF => cont!(gxm::set_front_stencil_ref(ctx, st)),
        gxm_nid::SET_BACK_STENCIL_REF => cont!(gxm::set_back_stencil_ref(ctx, st)),
        gxm_nid::SET_FRONT_STENCIL_FUNC => cont!(gxm::set_front_stencil_func(ctx, st)),
        gxm_nid::SET_BACK_STENCIL_FUNC => cont!(gxm::set_back_stencil_func(ctx, st)),
        gxm_nid::SET_VIEWPORT => cont!(gxm::set_viewport(ctx, st)),
        gxm_nid::SET_VIEWPORT_ENABLE => cont!(gxm::set_viewport_enable(ctx, st)),
        gxm_nid::SET_REGION_CLIP => cont!(gxm::set_region_clip(ctx, st)),
        gxm_nid::COLOR_SURFACE_GET_FORMAT => cont!(gxm::color_surface_get_format(ctx, st)),
        gxm_nid::COLOR_SURFACE_GET_TYPE => cont!(gxm::color_surface_get_type(ctx, st)),
        gxm_nid::COLOR_SURFACE_SET_CLIP => cont!(gxm::color_surface_set_clip(ctx, st)),
        gxm_nid::COLOR_SURFACE_GET_CLIP => cont!(gxm::color_surface_get_clip(ctx, st)),
        gxm_nid::COLOR_SURFACE_SET_FORMAT => cont!(gxm::color_surface_set_format(ctx, st)),
        gxm_nid::COLOR_SURFACE_GET_GAMMA_MODE => cont!(gxm::color_surface_get_gamma_mode(ctx, st)),
        gxm_nid::COLOR_SURFACE_SET_DITHER_MODE => cont!(gxm::color_surface_set_dither_mode(ctx, st)),
        gxm_nid::COLOR_SURFACE_GET_DITHER_MODE => cont!(gxm::color_surface_get_dither_mode(ctx, st)),
        gxm_nid::TEXTURE_GET_TYPE => cont!(gxm::texture_get_type(ctx, st)),
        gxm_nid::PROGRAM_PARAMETER_GET_SEMANTIC | gxm_nid::PROGRAM_PARAMETER_GET_SEMANTIC_PUBLIC => {
            cont!(gxm::param_get_semantic(ctx, st))
        }
        gxm_nid::PROGRAM_PARAMETER_GET_SEMANTIC_INDEX => {
            cont!(gxm::param_get_semantic_index(ctx, st))
        }
        // Texture sampler state: record wrap modes / LOD bias per texture (the plain
        // and "safe" variants set the same state; the safe one also validates on HW).
        gxm_nid::TEXTURE_SET_U_ADDR_MODE | gxm_nid::TEXTURE_SET_U_ADDR_MODE_SAFE => {
            cont!(gxm::texture_set_u_addr_mode(ctx))
        }
        gxm_nid::TEXTURE_SET_V_ADDR_MODE | gxm_nid::TEXTURE_SET_V_ADDR_MODE_SAFE => {
            cont!(gxm::texture_set_v_addr_mode(ctx))
        }
        gxm_nid::TEXTURE_SET_LOD_BIAS => cont!(gxm::texture_set_lod_bias(ctx)),
        gxm_nid::TEXTURE_SET_MIPMAP_COUNT => cont!(gxm::texture_set_mipmap_count(ctx)),
        gxm_nid::TEXTURE_SET_STRIDE => cont!(gxm::texture_set_stride(ctx)),
        gxm_nid::TEXTURE_SET_WIDTH | gxm_nid::TEXTURE_SET_WIDTH_INTERNAL => cont!(gxm::texture_set_dim(ctx, true)),
        gxm_nid::TEXTURE_SET_HEIGHT | gxm_nid::TEXTURE_SET_HEIGHT_INTERNAL => {
            cont!(gxm::texture_set_dim(ctx, false))
        }
        gxm_nid::TEXTURE_GET_NORMALIZE_MODE => cont!(gxm::texture_get_normalize_mode(ctx)),
        gxm_nid::TEXTURE_SET_NORMALIZE_MODE => cont!(gxm::texture_set_normalize_mode(ctx)),
        gxm_nid::TEXTURE_VALIDATE => cont!(gxm::texture_validate(ctx)),
        gxm_nid::TEXTURE_SET_LOD_MIN => cont!(gxm::texture_set_lod_min(ctx)),
        gxm_nid::TEXTURE_GET_LOD_MIN => cont!(gxm::texture_get_lod_min(ctx)),
        gxm_nid::DRAW => cont!(gxm::draw(ctx, st)),
        gxm_nid::DRAW_INSTANCED => cont!(gxm::draw_instanced(ctx, st)),
        gxm_nid::DISPLAY_QUEUE_ADD_ENTRY => {
            // The frame is complete and queued to flip; on hardware the caller waits
            // for the flip here. This is the ONE call that ends a display frame, and
            // so the only source of `Flip` - everything else that gives up the CPU
            // yields WITHOUT counting a frame.
            gxm::display_queue_add_entry(ctx, st);
            SvcOutcome::Flip
        }

        // --- iofilemgr: file IO -------------------------------------------------
        io_nid::IO_OPEN => cont!(iofilemgr::io_open(ctx, st)),
        io_nid::IO_CLOSE => cont!(iofilemgr::io_close(ctx, st)),
        // Reads park the caller for their modelled transfer time, so these two arms
        // return the outcome directly instead of forcing `Continue`.
        io_nid::IO_READ => iofilemgr::io_read(ctx, st),
        io_nid::IO_WRITE => cont!(iofilemgr::io_write(ctx, st)),
        io_nid::IO_LSEEK32 => cont!(iofilemgr::io_lseek32(ctx, st)),
        io_nid::IO_LSEEK => cont!(iofilemgr::io_lseek(ctx, st)),
        io_nid::IO_PREAD => iofilemgr::io_pread(ctx, st),
        io_nid::IO_PWRITE => cont!(iofilemgr::io_pwrite(ctx, st)),
        io_nid::IO_GETSTAT => cont!(iofilemgr::io_getstat(ctx, st)),
        io_nid::IO_GETSTAT_BY_FD => cont!(iofilemgr::io_getstat_by_fd(ctx, st)),
        io_nid::IO_CHSTAT_BY_FD => cont!(iofilemgr::io_chstat_by_fd(ctx, st)),
        io_nid::IO_MKDIR => cont!(iofilemgr::io_mkdir(ctx, st)),
        io_nid::IO_REMOVE => cont!(iofilemgr::io_remove(ctx, st)),
        io_nid::IO_DOPEN => cont!(iofilemgr::io_dopen(ctx, st)),
        io_nid::IO_DREAD => cont!(iofilemgr::io_dread(ctx, st)),
        io_nid::IO_DCLOSE => cont!(iofilemgr::io_dclose(ctx, st)),
        io_nid::IO_SYNC_BY_FD => cont!(iofilemgr::io_sync_by_fd(ctx, st)),
        // The same file operations, re-exported by SceLibKernel under its own NIDs.
        lk_nid::IO_RMDIR => cont!(iofilemgr::io_rmdir(ctx, st)),
        lk_nid::IO_RENAME => cont!(iofilemgr::io_rename(ctx, st)),
        lk_nid::IO_CHSTAT => cont!(iofilemgr::io_chstat(ctx, st)),
        lk_nid::IO_SYNC => cont!(iofilemgr::io_sync(ctx, st)),
        // Device control: a real per-command dispatch that stops the run on a command
        // it does not implement rather than inventing an answer.
        lk_nid::IO_DEVCTL => iofilemgr::io_devctl(ctx, st),
        lk_nid::IO_IOCTL => iofilemgr::io_ioctl(ctx, st),

        // --- thread and semaphore introspection, signals, module queries ---------
        lk_nid::GET_THREAD_INFO => cont!(libkernel::get_thread_info(ctx, st)),
        lk_nid::GET_SEMA_INFO => cont!(sync::get_sema_info(ctx, st)),
        lk_nid::GET_MUTEX_INFO => cont!(sync::get_mutex_info(ctx, st)),
        sync_nid::OPEN_SEMA => cont!(sync::open_sema(ctx, st)),
        tm_nid::CHANGE_THREAD_PRIORITY => cont!(threadmgr::change_thread_priority(ctx, st)),
        tm_nid::CHANGE_THREAD_PRIORITY2 => cont!(threadmgr::change_thread_priority2(ctx, st)),
        tm_nid::SEND_SIGNAL => cont!(libkernel::send_signal(ctx, st)),
        lk_nid::WAIT_SIGNAL => libkernel::wait_signal(ctx, st),
        lk_nid::GET_PROCESS_TIME_LOW => cont!(libkernel::get_process_time_low(ctx, st)),
        lk_nid::GET_OPEN_PS_ID => cont!(libkernel::get_open_ps_id(ctx, st)),
        lk_nid::GET_MODULE_INFO_BY_ADDR => cont!(libkernel::get_module_info_by_addr(ctx, st)),
        lk_nid::CALL_MODULE_EXIT => libkernel::call_module_exit(ctx, st),
        // The ARM EABI divide-by-zero hooks. The value the division yields is already
        // in r0 (r0:r1 for the long form) and the default handler returns it unchanged,
        // so these must not write a return value at all.
        lk_nid::AEABI_IDIV0 | lk_nid::AEABI_LDIV0 => libkernel::aeabi_div0(ctx, st),

        // --- SceFios2Kernel: the path overlay layer under FIOS2 ------------------
        fios2_nid::OVERLAY_ADD => cont!(fios2::overlay_add(ctx, st)),
        fios2_nid::OVERLAY_ADD_FOR_PROCESS => cont!(fios2::overlay_add_for_process(ctx, st)),
        fios2_nid::OVERLAY_MODIFY => cont!(fios2::overlay_modify(ctx, st)),
        fios2_nid::OVERLAY_MODIFY_FOR_PROCESS => cont!(fios2::overlay_modify_for_process(ctx, st)),
        fios2_nid::OVERLAY_REMOVE => cont!(fios2::overlay_remove(ctx, st)),
        fios2_nid::OVERLAY_REMOVE_FOR_PROCESS => cont!(fios2::overlay_remove_for_process(ctx, st)),
        fios2_nid::OVERLAY_GET_INFO => cont!(fios2::overlay_get_info(ctx, st)),
        fios2_nid::OVERLAY_GET_INFO_FOR_PROCESS => cont!(fios2::overlay_get_info_for_process(ctx, st)),
        fios2_nid::OVERLAY_GET_LIST => cont!(fios2::overlay_get_list(ctx, st)),
        fios2_nid::OVERLAY_RESOLVE_SYNC => cont!(fios2::overlay_resolve_sync(ctx, st)),
        fios2_nid::OVERLAY_RESOLVE_WITH_RANGE_SYNC => {
            cont!(fios2::overlay_resolve_with_range_sync(ctx, st))
        }
        fios2_nid::OVERLAY_GET_RECOMMENDED_SCHEDULER => {
            cont!(fios2::overlay_get_recommended_scheduler(ctx, st))
        }
        fios2_nid::OVERLAY_THREAD_IS_DISABLED => cont!(fios2::overlay_thread_is_disabled(ctx, st)),
        fios2_nid::OVERLAY_THREAD_SET_DISABLED => cont!(fios2::overlay_thread_set_disabled(ctx, st)),
        // The user library's `...02` spellings of the same calls, over the same registry: an
        // overlay one side adds is one the other side resolves.
        sv_nid::FIOS_OVERLAY_ADD_FOR_PROCESS => cont!(fios2::overlay_add_for_process(ctx, st)),
        sv_nid::FIOS_OVERLAY_GET_INFO_FOR_PROCESS => cont!(fios2::overlay_get_info_for_process(ctx, st)),
        sv_nid::FIOS_OVERLAY_MODIFY_FOR_PROCESS => cont!(fios2::overlay_modify_for_process(ctx, st)),
        sv_nid::FIOS_OVERLAY_REMOVE_FOR_PROCESS => cont!(fios2::overlay_remove_for_process(ctx, st)),
        sv_nid::FIOS_OVERLAY_GET_LIST => cont!(fios2::overlay_get_list(ctx, st)),
        // The two resolves are the exception: flat arguments, not the syscall args block.
        sv_nid::FIOS_OVERLAY_RESOLVE_SYNC => cont!(fios2::overlay_resolve_sync02(ctx, st)),
        sv_nid::FIOS_OVERLAY_RESOLVE_WITH_RANGE_SYNC => {
            cont!(fios2::overlay_resolve_with_range_sync02(ctx, st))
        }
        sv_nid::FIOS_OVERLAY_THREAD_IS_DISABLED => cont!(fios2::overlay_thread_is_disabled(ctx, st)),
        sv_nid::FIOS_OVERLAY_THREAD_SET_DISABLED => cont!(fios2::overlay_thread_set_disabled(ctx, st)),
        fios2_nid::DH_OPEN_SYNC => cont!(fios2::dh_open_sync(ctx, st)),
        fios2_nid::DH_READ_SYNC => cont!(fios2::dh_read_sync(ctx, st)),
        fios2_nid::DH_STAT_SYNC => cont!(fios2::dh_stat_sync(ctx, st)),
        fios2_nid::DH_CHSTAT_SYNC => cont!(fios2::dh_chstat_sync(ctx, st)),
        fios2_nid::DH_SYNC_SYNC => cont!(fios2::dh_sync_sync(ctx, st)),
        fios2_nid::DH_CLOSE_SYNC => cont!(fios2::dh_close_sync(ctx, st)),

        // --- SceLibDbg: the title's own assertions and log lines -----------------
        dbg_nid::ASSERTION_HANDLER => cont!(dbg::assertion_handler(ctx, st)),
        dbg_nid::LOGGING_HANDLER => cont!(dbg::logging_handler(ctx, st)),

        // --- process ------------------------------------------------------------
        pm_nid::LIBC_GETTIMEOFDAY => cont!(processmgr::libc_gettimeofday(ctx, st)),
        pm_nid::CALL_ABORT_HANDLER => processmgr::call_abort_handler(ctx, st),

        // --- sysmem: memory blocks ---------------------------------------------
        sm_nid::ALLOC_MEM_BLOCK => cont!(sysmem::alloc_mem_block(ctx, st)),
        sm_nid::GET_MEM_BLOCK_BASE => cont!(sysmem::get_mem_block_base(ctx, st)),
        sm_nid::FREE_MEM_BLOCK => cont!(sysmem::free_mem_block(ctx, st)),
        sm_nid::SET_GPO => cont!(sysmem::set_gpo(ctx, st)),
        sm_nid::FIND_MEM_BLOCK_BY_ADDR => cont!(sysmem::find_mem_block_by_addr(ctx, st)),
        sm_nid::GET_MEM_BLOCK_INFO_BY_ADDR => cont!(sysmem::get_mem_block_info_by_addr(ctx, st)),
        sm_nid::GET_MEM_BLOCK_INFO_BY_RANGE => cont!(sysmem::get_mem_block_info_by_range(ctx, st)),
        sm_nid::GET_MODEL | sm_nid::GET_MODEL_FOR_CDIALOG => cont!(sysmem::get_model(ctx, st)),
        sm_nid::IS_PS_VITA_TV => cont!(sysmem::is_ps_vita_tv(ctx, st)),
        sm_nid::GET_FREE_MEMORY_SIZE => cont!(sysmem::get_free_memory_size(ctx, st)),
        sm_nid::ALLOC_MEM_BLOCK_FOR_VM => cont!(sysmem::alloc_mem_block_for_vm(ctx, st)),
        sm_nid::OPEN_VM_DOMAIN | sm_nid::CLOSE_VM_DOMAIN => cont!(sysmem::switch_vm_domain(ctx, st)),
        sm_nid::SYNC_VM_DOMAIN => cont!(sysmem::sync_vm_domain(ctx, st)),

        // --- display ------------------------------------------------------------
        display_nid::SET_FRAME_BUF => cont!(display::set_frame_buf(ctx, st)),
        display_nid::GET_FRAME_BUF => cont!(display::get_frame_buf(ctx, st)),
        // A real timed vblank wait (parks under the preemptive scheduler).
        //
        // The `CB` spellings share each handler. A `CB` wait additionally runs the
        // calling thread's pending callbacks, and here that is already true of every
        // wait: this engine delivers callbacks at host-call boundaries, which is where
        // a parked thread resumes. So the difference hardware draws - whether THIS wait
        // is a delivery point - does not exist for us, and folding them is exact rather
        // than an approximation.
        display_nid::WAIT_VBLANK_START_MULTI | display_nid::WAIT_VBLANK_START_MULTI_CB => {
            display::wait_vblank_start_multi(ctx, st)
        }
        display_nid::WAIT_VBLANK_START | display_nid::WAIT_VBLANK_START_CB => {
            display::wait_vblank_start(ctx, st)
        }
        display_nid::WAIT_SET_FRAME_BUF | display_nid::WAIT_SET_FRAME_BUF_CB => {
            display::wait_set_frame_buf(ctx, st)
        }
        display_nid::WAIT_SET_FRAME_BUF_MULTI | display_nid::WAIT_SET_FRAME_BUF_MULTI_CB => {
            display::wait_set_frame_buf_multi(ctx, st)
        }
        display_nid::GET_VCOUNT => cont!(display::get_vcount(ctx, st)),
        display_nid::GET_REFRESH_RATE => cont!(display::get_refresh_rate(ctx, st)),

        // --- ctrl: input --------------------------------------------------------
        ctrl_nid::PEEK_BUFFER_POSITIVE | ctrl_nid::PEEK_BUFFER_POSITIVE_EXT => {
            cont!(ctrl::peek_buffer_positive(ctx, st))
        }
        // The "2" spellings report the shoulders as L1/R1 - see `ctrl::shoulders_as_l1_r1`.
        ctrl_nid::PEEK_BUFFER_POSITIVE2 | ctrl_nid::PEEK_BUFFER_POSITIVE_EXT2 => {
            cont!(ctrl::peek_buffer_v2(ctx, st, false))
        }
        ctrl_nid::PEEK_BUFFER_NEGATIVE2 => cont!(ctrl::peek_buffer_v2(ctx, st, true)),
        ctrl_nid::READ_BUFFER_POSITIVE_EXT => ctrl::read_buffer(ctx, st, false, false),
        ctrl_nid::READ_BUFFER_POSITIVE2 | ctrl_nid::READ_BUFFER_POSITIVE_EXT2 => ctrl::read_buffer(ctx, st, false, true),
        ctrl_nid::READ_BUFFER_NEGATIVE2 => ctrl::read_buffer(ctx, st, true, true),
        ctrl_nid::READ_BUFFER_POSITIVE => ctrl::read_buffer_positive(ctx, st),
        ctrl_nid::PEEK_BUFFER_NEGATIVE => cont!(ctrl::peek_buffer_negative(ctx, st)),
        ctrl_nid::READ_BUFFER_NEGATIVE => ctrl::read_buffer_negative(ctx, st),
        ctrl_nid::SET_SAMPLING_MODE => cont!(ctrl::set_sampling_mode(ctx, st, 0)),
        ctrl_nid::SET_SAMPLING_MODE_EXT => cont!(ctrl::set_sampling_mode(ctx, st, 1)),
        ctrl_nid::GET_SAMPLING_MODE => cont!(ctrl::get_sampling_mode(ctx, st, 0)),
        ctrl_nid::GET_SAMPLING_MODE_EXT => cont!(ctrl::get_sampling_mode(ctx, st, 1)),

        // --- ngs / audio --------------------------------------------------------
        ngs_nid::SYSTEM_GET_REQUIRED_MEMORY_SIZE => cont!(ngs::system_get_required_memory_size(ctx, st)),
        ngs_nid::SYSTEM_INIT => cont!(ngs::system_init(ctx, st)),
        ngs_nid::RACK_GET_REQUIRED_MEMORY_SIZE => cont!(ngs::rack_get_required_memory_size(ctx, st)),
        ngs_nid::RACK_INIT => cont!(ngs::rack_init(ctx, st)),
        ngs_nid::RACK_GET_VOICE_HANDLE => cont!(ngs::rack_get_voice_handle(ctx, st)),
        ngs_nid::VOICE_GET_STATE_DATA => cont!(ngs::voice_get_state_data(ctx, st)),
        ngs_nid::VOICE_LOCK_PARAMS => cont!(ngs::voice_lock_params(ctx, st)),
        ngs_nid::VOICE_DEF_GET_SIMPLE_ATRAC9
        | ngs_nid::VOICE_DEF_GET_MASTER_BUSS
        | ngs_nid::VOICE_DEF_GET_REVERB_BUSS
        | ngs_nid::VOICE_DEF_GET_EQ_BUSS
        | ngs_nid::VOICE_DEF_GET_SIMPLE_VOICE
        | ngs_nid::VOICE_DEF_GET_MIXER_BUSS
        | ngs_nid::VOICE_DEF_GET_COMPRESSOR_BUSS
        | ngs_nid::VOICE_DEF_GET_DELAY_BUSS
        | ngs_nid::VOICE_DEF_GET_DISTORTION_BUSS
        | ngs_nid::VOICE_DEF_GET_COMPRESSOR_SIDE_CHAIN_BUSS
        | ngs_nid::VOICE_DEF_GET_SCREAM_ATRAC9_VOICE
        | ngs_nid::VOICE_DEF_GET_SCREAM_VOICE
        | ngs_nid::VOICE_DEF_GET_TEMPLATE1
        | ngs_nid::VOICE_DEF_GET_ATRAC9_VOICE
        | ngs_nid::VOICE_DEF_GET_SAS_EMU_VOICE
        | ngs_nid::VOICE_DEF_GET_ENVELOPE_BUSS => {
            // One blob per definition, keyed by the NID this call arrived on - the pointer
            // is the only thing a rack description says about what it is made of.
            let addr = ngs::voice_def_get_for(st, func_nid);
            ctx.ret(addr);
            SvcOutcome::Continue
        }
        ngs_nid::PATCH_CREATE_ROUTING => cont!(ngs::patch_create_routing(ctx, st)),
        ngs_nid::VOICE_GET_OUTPUT_PATCH => cont!(ngs::voice_get_output_patch(ctx, st)),
        // The remaining NGS calls are state transitions / per-frame pumps that
        // succeed silently: update/flags/release, voice play/keyoff/kill/pause/
        // resume, param unlock, callbacks, bypass, patch info,
        // out-of-range query (0 = in range).
        ngs_nid::SYSTEM_UPDATE => cont!(ngs::system_update(ctx, st)),
        ngs_nid::VOICE_UNLOCK_PARAMS => cont!(ngs::voice_unlock_params(ctx, st)),
        ngs_nid::VOICE_SET_PARAMS_BLOCK => cont!(ngs::voice_set_params_block(ctx, st)),
        // The callbacks a streaming title lives by: the player module's buffer-boundary
        // callback and the voice-finished one. See `ngs::player_event_calls`.
        ngs_nid::VOICE_SET_MODULE_CALLBACK => cont!(ngs::voice_set_module_callback(ctx, st)),
        ngs_nid::VOICE_SET_FINISHED_CALLBACK => cont!(ngs::voice_set_finished_callback(ctx, st)),
        // Releasing a rack (or the whole system) stops its voices - see `ngs::rack_release`.
        ngs_nid::RACK_RELEASE => cont!(ngs::rack_release(ctx, st)),
        ngs_nid::SYSTEM_RELEASE => cont!(ngs::system_release(ctx, st)),
        // The callback is where a parameter block that FAILS VALIDATION is reported. This NGS
        // applies what it can read and never range-checks a block into an error, so there is
        // nothing to deliver and registering succeeds. If validation is ever added, this is
        // the callback it must call.
        ngs_nid::SYSTEM_SET_PARAM_ERROR_CALLBACK => cont!(ctx.ret(0)),
        ngs_nid::SYSTEM_SET_FLAGS
        | ngs_nid::VOICE_BYPASS_MODULE
        | ngs_nid::VOICE_GET_PARAMS_OUT_OF_RANGE
        // System lock/unlock guard the mix graph; single-thread-of-control here, so
        // there is no contention - both succeed immediately.
        | ngs_nid::SYSTEM_LOCK
        | ngs_nid::SYSTEM_UNLOCK => cont!(ctx.ret(0)),
        // Where a run of samples lies in an ATRAC9 stream - see `ngs::at9_get_section_details`.
        ngs_nid::AT9_GET_SECTION_DETAILS => cont!(ngs::at9_get_section_details(ctx, st)),
        // Sizes the title's volume matrix - see `ngs::patch_get_info`.
        ngs_nid::PATCH_GET_INFO => cont!(ngs::patch_get_info(ctx, st)),
        // Takes a patch out of the mix graph - see `ngs::patch_remove_routing`.
        ngs_nid::PATCH_REMOVE_ROUTING => cont!(ngs::patch_remove_routing(ctx, st)),
        ngs_nid::VOICE_PLAY => cont!(ngs::voice_play(ctx, st)),
        // The routing volumes: without these every voice mixes at unity and the sum
        // clips. See `ngs::voice_patch_set_volume`.
        ngs_nid::VOICE_PATCH_SET_VOLUME => cont!(ngs::voice_patch_set_volume(ctx, st)),
        ngs_nid::VOICE_PATCH_SET_VOLUMES_MATRIX => {
            cont!(ngs::voice_patch_set_volumes_matrix(ctx, st))
        }
        ngs_nid::VOICE_KEY_OFF | ngs_nid::VOICE_KILL => cont!(ngs::voice_stop(ctx, st)),
        ngs_nid::VOICE_PAUSE => cont!(ngs::voice_set_paused(ctx, st, true)),
        ngs_nid::VOICE_RESUME => cont!(ngs::voice_set_paused(ctx, st, false)),
        ngs_nid::VOICE_INIT => cont!(ngs::voice_init(ctx, st)),
        ngs_nid::VOICE_GET_INFO => cont!(ngs::voice_get_info(ctx, st)),
        audio_nid::OUT_OPEN_PORT => cont!(audio::out_open_port(ctx, st)),
        audio_nid::OUT_OUTPUT => audio::out_output(ctx, st),
        audio_nid::OUT_SET_VOLUME => cont!(audio::out_set_volume(ctx, st)),
        audio_nid::OUT_RELEASE_PORT => cont!(audio::out_release_port(ctx, st)),
        audio_nid::OUT_GET_ADOPT => cont!(audio::out_get_adopt(ctx, st)),
        audio_nid::OUT_GET_REST_SAMPLE => cont!(audio::out_get_rest_sample(ctx, st)),

        // --- pvf: font library --------------------------------------------------
        pvf_nid::NEW_LIB => cont!(pvf::new_lib(ctx, st)),
        pvf_nid::DONE_LIB => cont!(pvf::done_lib(ctx, st)),
        pvf_nid::OPEN => cont!(pvf::open(ctx, st)),
        pvf_nid::OPEN_USER_FILE => cont!(pvf::open_user_file(ctx, st)),
        pvf_nid::OPEN_USER_MEMORY => cont!(pvf::open_user_memory(ctx, st)),
        pvf_nid::CLOSE => cont!(pvf::close(ctx, st)),
        pvf_nid::SET_EM => cont!(pvf::set_em(ctx, st)),
        pvf_nid::SET_RESOLUTION => cont!(pvf::set_resolution(ctx, st)),
        pvf_nid::SET_CHAR_SIZE => cont!(pvf::set_char_size(ctx, st)),
        pvf_nid::SET_SKEW_VALUE => cont!(pvf::set_skew_value(ctx, st)),
        pvf_nid::IS_ELEMENT => cont!(pvf::is_element(ctx, st)),
        pvf_nid::GET_FONT_INFO => cont!(pvf::get_font_info(ctx, st)),
        pvf_nid::GET_CHAR_INFO => cont!(pvf::get_char_info(ctx, st)),
        pvf_nid::GET_CHAR_IMAGE_RECT => cont!(pvf::get_char_image_rect(ctx, st)),
        pvf_nid::GET_CHAR_GLYPH_IMAGE => cont!(pvf::get_char_glyph_image(ctx, st)),
        pvf_nid::PIXEL_TO_POINT_H => cont!(pvf::pixel_to_point_h(ctx, st)),
        pvf_nid::PIXEL_TO_POINT_V => cont!(pvf::pixel_to_point_v(ctx, st)),

        // --- processmgr: process param, std streams, time ----------------------
        pm_nid::GET_PROCESS_PARAM => cont!(processmgr::get_process_param(ctx, st)),
        pm_nid::GET_STDIN => cont!(processmgr::get_stdin(ctx, st)),
        pm_nid::GET_STDOUT => cont!(processmgr::get_stdout(ctx, st)),
        pm_nid::GET_STDERR => cont!(processmgr::get_stderr(ctx, st)),
        pm_nid::LIBC_TIME => cont!(processmgr::libc_time(ctx, st)),
        pm_nid::LIBC_GMTIME_R | pm_nid::LIBC_LOCALTIME_R => cont!(processmgr::libc_gmtime_r(ctx, st)),
        pm_nid::LIBC_MKTIME => cont!(processmgr::libc_mktime(ctx, st)),
        pm_nid::LIBC_CLOCK => cont!(processmgr::libc_clock(ctx, st)),
        pm_nid::POWER_TICK | pm_nid::POWER_LOCK | pm_nid::POWER_UNLOCK => cont!(ctx.ret(0)),
        pm_nid::GET_CURRENT_PROCESS => cont!(threadmgr::get_process_id(ctx, st)),
        pm_nid::GET_REMOTE_PROCESS_TIME => libkernel::get_remote_process_time(ctx, st),

        // --- services: sysmodule / net / http / np / rtc / apputil / touch -----
        sv_nid::SYSMODULE_IS_LOADED => cont!(services::sysmodule_is_loaded(ctx, st)),
        sv_nid::NET_CTL_INET_GET_STATE => cont!(services::netctl_inet_get_state(ctx, st)),
        sv_nid::NET_CTL_INET_GET_INFO => cont!(services::netctl_inet_get_info(ctx, st)),
        sv_nid::NET_CTL_INET_REGISTER_CALLBACK => cont!(services::netctl_register_callback(ctx, st)),
        sv_nid::NET_CTL_CHECK_CALLBACK => cont!(services::net_check_callback(ctx, st)),
        sv_nid::NP_REGISTER_SERVICE_STATE_CALLBACK => {
            cont!(services::np_register_service_state_callback(ctx, st))
        }
        sv_nid::NP_CHECK_CALLBACK => cont!(services::np_check_callback(ctx, st)),
        sv_nid::NP_BASIC_GET_FRIEND_LIST_ENTRY_COUNT => {
            cont!(services::np_basic_get_friend_list_entry_count(ctx, st))
        }
        sv_nid::RTC_GET_CURRENT_CLOCK => cont!(services::rtc_get_current_clock(ctx, st)),
        sv_nid::RTC_SET_TIME64_T => cont!(services::rtc_set_time64_t(ctx, st)),
        // SceAppUtil: the app-event queue (permanently empty offline) and the savedata
        // remove/quota pair, both of which act on the real guest filesystem.
        sv_nid::APPUTIL_RECEIVE_APP_EVENT => cont!(services::apputil_receive_app_event(ctx, st)),
        sv_nid::APPUTIL_APP_EVENT_PARSE_NEAR_GIFT
        | sv_nid::APPUTIL_APP_EVENT_PARSE_NP_BASIC_JOINABLE_PRESENCE
        | sv_nid::APPUTIL_APP_EVENT_PARSE_NP_INVITE_MESSAGE
        | sv_nid::APPUTIL_APP_EVENT_PARSE_LIVE_AREA
        | sv_nid::APPUTIL_APP_EVENT_PARSE_NP_APP_DATA_MESSAGE => {
            cont!(services::apputil_app_event_parse(ctx, st))
        }
        sv_nid::APPUTIL_SAVEDATA_DATA_REMOVE => cont!(services::apputil_savedata_data_remove(ctx, st)),
        sv_nid::APPUTIL_SAVEDATA_GET_QUOTA => cont!(services::apputil_savedata_get_quota(ctx, st)),
        sv_nid::NET_CTL_INET_GET_RESULT | sv_nid::NET_CTL_ADHOC_GET_RESULT => {
            cont!(services::net_ctl_get_result(ctx, st))
        }
        sv_nid::APPMGR_RECEIVE_SYSTEM_EVENT => cont!(services::appmgr_receive_system_event(ctx, st)),
        // The console's shell side, for system-mode homebrew (see `vita::shell`).
        sv_nid::APPMGR_LAUNCH_APP_BY_URI => cont!(shell::launch_app_by_uri(ctx, st)),
        sv_nid::APPMGR_LAUNCH_APP_BY_NAME => cont!(shell::launch_app_by_name(ctx, st)),
        sv_nid::APPMGR_LAUNCH_APP_BY_NAME2 => cont!(shell::launch_app_by_name2(ctx, st)),
        sv_nid::APPMGR_GET_APP_PARAM => cont!(shell::get_app_param(ctx, st)),
        sv_nid::APPMGR_GAME_DATA_MOUNT => cont!(shell::game_data_mount(ctx, st)),
        sv_nid::APPMGR_UMOUNT => cont!(shell::umount(ctx, st)),
        sv_nid::APPMGR_GET_DEV_INFO => cont!(shell::get_dev_info(ctx, st)),
        sv_nid::SHELL_UTIL_LOCK => cont!(shell::shell_util_lock(ctx, st)),
        sv_nid::SHELL_UTIL_UNLOCK => cont!(shell::shell_util_unlock(ctx, st)),
        sv_nid::REG_MGR_GET_KEY_INT => cont!(shell::reg_get_key_int(ctx, st)),
        sv_nid::REG_MGR_GET_KEY_STR => cont!(shell::reg_get_key_str(ctx, st)),
        sv_nid::KERNEL_GET_SYSTEM_SW_VERSION => cont!(shell::get_system_sw_version(ctx, st)),
        sv_nid::KERNEL_LOAD_START_MODULE => cont!(shell::load_start_module(ctx, st)),
        sv_nid::NET_ETHER_NTOSTR => cont!(shell::net_ether_ntostr(ctx, st)),
        sv_nid::SQLITE3_OPEN_V2 => cont!(shell::sqlite_open_v2(ctx, st)),
        sv_nid::SQLITE3_CLOSE => cont!(shell::sqlite_close(ctx, st)),
        sv_nid::SQLITE3_PREPARE_V2 => cont!(shell::sqlite_prepare_v2(ctx, st)),
        sv_nid::SQLITE3_FINALIZE => cont!(shell::sqlite_finalize(ctx, st)),
        sv_nid::PROMOTER_UTILITY_DELETE_PKG | sv_nid::PROMOTER_UTILITY_PROMOTE_PKG_WITH_RIF => {
            cont!(shell::promoter_refused(ctx, st))
        }
        sv_nid::KERNEL_STOP_UNLOAD_MODULE | sv_nid::VSH_SEARCH_MODULE_BY_NAME => {
            cont!(shell::no_such_module(ctx, st))
        }
        sv_nid::TAI_LOAD_KERNEL_MODULE
        | sv_nid::TAI_START_KERNEL_MODULE_FOR_USER
        | sv_nid::TAI_STOP_UNLOAD_KERNEL_MODULE_FOR_USER => {
            cont!(shell::tai_refused(ctx, st))
        }
        sv_nid::SQLITE3_STEP | sv_nid::SQLITE3_BIND_TEXT => cont!(shell::sqlite_misuse(ctx, st)),
        sv_nid::POWER_REQUEST_COLD_RESET => shell::cold_reset(ctx, st),
        // Ends the run rather than returning: the title asked to be replaced.
        sv_nid::APPMGR_LOAD_EXEC => services::appmgr_load_exec(ctx, st),
        sv_nid::SHUTTER_SOUND_PLAY => cont!(services::shutter_sound_play(ctx, st)),
        sv_nid::PHOTO_EXPORT_FROM_DATA => cont!(services::photo_export_from_data(ctx, st)),
        // SceNp, offline: see the module's own section for why each of these reports
        // signed-out rather than fabricating an account, a ticket or a friend list.
        sv_nid::NP_GET_SERVICE_STATE => cont!(services::np_get_service_state(ctx, st)),
        sv_nid::NP_BASIC_GET_FRIEND_LIST_ENTRIES => {
            cont!(services::np_basic_get_friend_list_entries(ctx, st))
        }
        sv_nid::NP_BASIC_GET_GAME_JOINING_PRESENCE => {
            cont!(services::np_basic_get_game_joining_presence(ctx, st))
        }
        sv_nid::NP_BASIC_SET_IN_GAME_PRESENCE | sv_nid::NP_BASIC_UNREGISTER_HANDLER => {
            cont!(services::np_basic_presence_ok(ctx, st))
        }
        sv_nid::NP_AUTH_DESTROY_REQUEST => cont!(services::np_auth_destroy_request(ctx, st)),
        sv_nid::NP_AUTH_CREATE_START_REQUEST
        | sv_nid::NP_AUTH_GET_TICKET
        | sv_nid::NP_AUTH_GET_TICKET_PARAM
        | sv_nid::NP_AUTH_GET_ENTITLEMENT_BY_ID
        | sv_nid::NP_AUTH_GET_ENTITLEMENT_ID_LIST => cont!(services::np_auth_signed_out(ctx, st)),
        sv_nid::NP_ACTIVITY_POST_STATUS => cont!(services::np_activity_post_status(ctx, st)),
        sv_nid::RTC_GET_CURRENT_CLOCK_LOCAL_TIME => {
            cont!(services::rtc_get_current_clock_local_time(ctx, st))
        }
        sv_nid::RTC_GET_CURRENT_TICK => cont!(services::rtc_get_current_tick(ctx, st)),
        sv_nid::RTC_GET_ACCUMULATIVE_TIME => cont!(services::rtc_get_accumulative_time(ctx, st)),
        sv_nid::RTC_GET_TICK_RESOLUTION => cont!(services::rtc_get_tick_resolution(ctx, st)),
        sv_nid::RTC_CONVERT_UTC_TO_LOCAL_TIME | sv_nid::RTC_CONVERT_LOCAL_TIME_TO_UTC => {
            cont!(services::rtc_convert_time_zone(ctx, st))
        }
        sv_nid::RTC_GET_TICK => cont!(services::rtc_get_tick(ctx, st)),
        sv_nid::RTC_GET_TIME64_T => cont!(services::rtc_get_time64_t(ctx, st)),
        sv_nid::RTC_GET_WIN32_FILE_TIME => cont!(services::rtc_get_win32_file_time(ctx, st)),
        sv_nid::RTC_GET_TIME_T => cont!(services::rtc_get_time_t(ctx, st)),
        sv_nid::RTC_GET_CURRENT_NETWORK_TICK => {
            cont!(services::rtc_get_current_network_tick(ctx, st))
        }
        sv_nid::RTC_SET_TICK => cont!(services::rtc_set_tick(ctx, st)),
        // The sceRtcTickAdd* family, by unit. `true` marks the forms whose count is a
        // 64-bit SceLong64 (an aligned register pair), `false` a plain int.
        sv_nid::RTC_TICK_ADD_TICKS => cont!(services::rtc_tick_add_fixed(ctx, 1, true)),
        sv_nid::RTC_TICK_ADD_MICROSECONDS => cont!(services::rtc_tick_add_fixed(ctx, 1, true)),
        sv_nid::RTC_TICK_ADD_SECONDS => cont!(services::rtc_tick_add_fixed(ctx, 1_000_000, true)),
        sv_nid::RTC_TICK_ADD_MINUTES => cont!(services::rtc_tick_add_fixed(ctx, 60_000_000, true)),
        sv_nid::RTC_TICK_ADD_HOURS => cont!(services::rtc_tick_add_fixed(ctx, 3_600_000_000, false)),
        sv_nid::RTC_TICK_ADD_DAYS => {
            cont!(services::rtc_tick_add_fixed(ctx, 86_400_000_000, false))
        }
        sv_nid::RTC_TICK_ADD_WEEKS => {
            cont!(services::rtc_tick_add_fixed(ctx, 7 * 86_400_000_000, false))
        }
        sv_nid::RTC_TICK_ADD_MONTHS => cont!(services::rtc_tick_add_calendar(ctx, 1)),
        sv_nid::RTC_TICK_ADD_YEARS => cont!(services::rtc_tick_add_calendar(ctx, 12)),
        sv_nid::MOTION_GET_STATE => cont!(services::motion_get_state(ctx, st)),
        // Motion tuning knobs. The modelled device is perfectly still and perfectly
        // level, so a deadband and a tilt correction change nothing about what
        // `sceMotionGetState` reports - but they are accepted, because refusing them
        // would fail a title's sensor setup for a setting that cannot matter here.
        // ...and they are HELD, because each has a getter that reads it back.
        sv_nid::MOTION_SET_DEADBAND => cont!(services::motion_set_tuning(ctx, st, false)),
        sv_nid::MOTION_SET_TILT_CORRECTION => cont!(services::motion_set_tuning(ctx, st, true)),
        sv_nid::MOTION_GET_DEADBAND => cont!(services::motion_get_tuning(ctx, st, false)),
        sv_nid::MOTION_GET_TILT_CORRECTION => cont!(services::motion_get_tuning(ctx, st, true)),
        sv_nid::MOTION_ROTATE_YAW => cont!(services::motion_rotate_yaw(ctx, st)),
        sv_nid::RTC_GET_DAY_OF_WEEK => cont!(services::rtc_get_day_of_week(ctx, st)),
        sv_nid::RTC_FORMAT_RFC3339 => cont!(services::rtc_format_rfc3339(ctx, st)),
        sv_nid::RTC_GET_DAYS_IN_MONTH => cont!(services::rtc_get_days_in_month(ctx, st)),
        sv_nid::RTC_IS_LEAP_YEAR => cont!(services::rtc_is_leap_year(ctx, st)),
        sv_nid::RTC_CHECK_VALID => cont!(services::rtc_check_valid(ctx, st)),
        sv_nid::RTC_COMPARE_TICK => cont!(services::rtc_compare_tick(ctx, st)),
        sv_nid::RTC_SET_TIME_T => cont!(services::rtc_set_time_t(ctx, st)),
        sv_nid::RTC_SET_WIN32_FILE_TIME => cont!(services::rtc_set_win32_file_time(ctx, st)),
        sv_nid::RTC_GET_DOS_TIME => cont!(services::rtc_get_dos_time(ctx, st)),
        sv_nid::RTC_SET_DOS_TIME => cont!(services::rtc_set_dos_time(ctx, st)),
        sv_nid::RTC_FORMAT_RFC3339_LOCAL_TIME => {
            cont!(services::rtc_format_rfc3339_local_time(ctx, st))
        }
        sv_nid::RTC_PARSE_RFC3339 => cont!(services::rtc_parse_rfc3339(ctx, st)),
        sv_nid::RTC_FORMAT_RFC2822_LOCAL_TIME => {
            cont!(services::rtc_format_rfc2822_local_time(ctx, st))
        }
        sv_nid::APPUTIL_SYSTEM_PARAM_GET_INT => cont!(services::apputil_system_param_get_int(ctx, st)),
        sv_nid::APPUTIL_APP_PARAM_GET_INT => cont!(services::apputil_app_param_get_int(ctx, st)),
        sv_nid::LIVE_AREA_GET_STATUS => cont!(services::live_area_get_status(ctx, st)),
        sv_nid::APPUTIL_SYSTEM_PARAM_GET_STRING => cont!(services::apputil_system_param_get_string(ctx, st)),
        sv_nid::APPUTIL_DRM_OPEN => cont!(services::apputil_drm_open(ctx, st)),
        sv_nid::APPUTIL_DRM_CLOSE => cont!(services::apputil_drm_close(ctx, st)),
        sv_nid::APPUTIL_SAVEDATA_SLOT_GET_PARAM => {
            cont!(services::apputil_savedata_slot_get_param(ctx, st))
        }
        sv_nid::APPUTIL_SAVEDATA_SLOT_CREATE => {
            cont!(services::apputil_savedata_slot_create(ctx, st))
        }
        sv_nid::APPUTIL_SAVEDATA_SLOT_SET_PARAM => {
            cont!(services::apputil_savedata_slot_set_param(ctx, st))
        }
        sv_nid::APPUTIL_SAVEDATA_SLOT_DELETE => {
            cont!(services::apputil_savedata_slot_delete(ctx, st))
        }
        sv_nid::APPUTIL_SAVE_SAFE_MEMORY => cont!(services::apputil_safe_memory(ctx, st, true)),
        sv_nid::APPUTIL_LOAD_SAFE_MEMORY => cont!(services::apputil_safe_memory(ctx, st, false)),
        sv_nid::APPUTIL_SAVEDATA_DATA_SAVE => {
            cont!(services::apputil_savedata_data_save(ctx, st))
        }
        sv_nid::APP_MGR_GET_APP_STATE => cont!(services::app_mgr_get_app_state(ctx, st)),
        sv_nid::APP_MGR_IS_GAME_PROGRAM => cont!(services::app_mgr_is_game_program(ctx, st)),
        sv_nid::FIOS_OVERLAY_GET_RECOMMENDED_SCHEDULER => {
            cont!(services::fios_overlay_get_recommended_scheduler(ctx, st))
        }
        // Offline services with an out-param handle to hand back.
        sv_nid::NETCTL_ADHOC_REGISTER_CALLBACK => {
            cont!(services::netctl_adhoc_register_callback(ctx, st))
        }
        sv_nid::NETCTL_ADHOC_GET_IN_ADDR => cont!(services::netctl_adhoc_get_in_addr(ctx, st)),
        sv_nid::NETCTL_ADHOC_GET_STATE => cont!(services::netctl_adhoc_get_state(ctx, st)),
        sv_nid::NETCTL_ADHOC_GET_PEER_LIST => {
            cont!(services::netctl_adhoc_get_peer_list(ctx, st))
        }
        sv_nid::NETCTL_ADHOC_DISCONNECT => cont!(services::netctl_adhoc_disconnect(ctx, st)),
        sv_nid::ADHOC_MATCHING_INIT => cont!(net::adhoc_matching_init(ctx, st)),
        sv_nid::ADHOC_MATCHING_CREATE => cont!(net::adhoc_matching_create(ctx, st)),
        sv_nid::ADHOC_MATCHING_START => cont!(net::adhoc_matching_set_started(ctx, st, true)),
        sv_nid::ADHOC_MATCHING_STOP => cont!(net::adhoc_matching_set_started(ctx, st, false)),
        sv_nid::ADHOC_MATCHING_DELETE => cont!(net::adhoc_matching_delete(ctx, st)),
        sv_nid::ADHOC_MATCHING_SELECT_TARGET => cont!(net::adhoc_matching_select_target(ctx, st)),
        sv_nid::ADHOC_MATCHING_TERM => cont!(net::adhoc_matching_term(ctx, st)),
        // Both name a PEER on a context no peer has ever appeared on - see the handlers for
        // why the send REFUSES and the cancel succeeds.
        sv_nid::ADHOC_MATCHING_SEND_DATA => cont!(net::adhoc_matching_send_data(ctx, st)),
        sv_nid::ADHOC_MATCHING_CANCEL_TARGET => cont!(net::adhoc_matching_cancel_target(ctx, st)),
        sv_nid::ADHOC_MATCHING_GET_MEMBERS => cont!(net::adhoc_matching_get_members(ctx, st)),
        sv_nid::ADHOC_MATCHING_SET_HELLO_OPT => cont!(net::adhoc_matching_set_hello_opt(ctx, st)),
        sv_nid::NET_CTL_GET_NAT_INFO => cont!(services::netctl_get_nat_info(ctx, st)),
        sv_nid::APPUTIL_STORE_BROWSE => cont!(services::apputil_store_browse(ctx, st)),
        sv_nid::APPUTIL_BGDL_GET_STATUS => cont!(services::apputil_bgdl_get_status(ctx, st)),
        sv_nid::NET_CHECK_DIALOG_GET_PS3_CONNECT_INFO => {
            cont!(services::net_check_dialog_get_ps3_connect_info(ctx, st))
        }
        sv_nid::MP4_OPEN_FILE => cont!(video::mp4_open_file(ctx, st)),
        sv_nid::MP4_START_FILE_STREAMING => cont!(video::mp4_start_file_streaming(ctx, st)),
        sv_nid::MP4_CLOSE_FILE => cont!(video::mp4_close_file(ctx, st)),
        sv_nid::MP4_RELEASE_BUFFER_7B4832FE => cont!(video::mp4_release_buffer(ctx, st)),
        sv_nid::MP4_GET_NEXT_UNIT_8BE0E3D3 => cont!(video::mp4_get_next_unit(ctx, st)),
        sv_nid::MP4_GET_STREAM_INFO => cont!(video::mp4_get_stream_info(ctx, st)),
        sv_nid::MP4_STOP_FILE_STREAMING_C05DFF01 => cont!(video::mp4_stop_file_streaming(ctx, st)),
        sv_nid::MP4_ENABLE_STREAM_609E57AD => cont!(video::mp4_enable_stream(ctx, st)),
        sv_nid::MP4_GET_NEXT_SYNC_UNIT => cont!(video::mp4_get_sync_unit(ctx, st, video::SyncStep::Next)),
        sv_nid::MP4_GET_PREV_SYNC_UNIT => cont!(video::mp4_get_sync_unit(ctx, st, video::SyncStep::Prev)),
        sv_nid::MP4_JUMP_PTS => cont!(video::mp4_jump_pts(ctx, st)),
        sv_nid::MP4_PTS_TO_TIME => cont!(video::mp4_convert_time(ctx, st, true)),
        sv_nid::MP4_TIME_TO_PTS => cont!(video::mp4_convert_time(ctx, st, false)),
        sv_nid::MP4_FLUSH_FILE_READER => cont!(video::mp4_flush_file_reader(ctx, st)),
        sv_nid::MP4_RESUME_FILE_READER_CB91CEBC => cont!(video::mp4_resume_file_reader(ctx, st)),
        sv_nid::MP4_SET_AVAILABLE_BW => cont!(video::mp4_set_available_bw(ctx, st)),
        sv_nid::MP4_GET_AVAILABLE_BW => cont!(video::mp4_get_available_bw(ctx, st)),
        sv_nid::MP4_A870587F => cont!(video::mp4_a870587f(ctx, st)),
        // NOT `cont!`: a unit that is not due yet parks the caller briefly rather than being
        // refused into a spin. See `video::mp4_get_next_unit_info`.
        sv_nid::MP4_GET_NEXT_UNIT => video::mp4_get_next_unit_info(ctx, st),
        sv_nid::MP4_RESET_40351E1A => cont!(video::mp4_reset(ctx, st)),
        // NOT `cont!`: reading a unit is a STORAGE read on the device and is paced like
        // one, or the demuxer outruns the decoder. See `video::mp4_get_next_unit_data`.
        sv_nid::MP4_GET_NEXT_UNIT_DATA => video::mp4_get_next_unit_data(ctx, st),
        // SceVideodec / SceAvcdec: the guest decodes the movie itself.
        vd_nid::VIDEODEC_QUERY_MEM_SIZE => cont!(avcdec::videodec_query_mem_size(ctx, st)),
        vd_nid::VIDEODEC_INIT_LIBRARY => cont!(avcdec::videodec_init_library(ctx, st)),
        vd_nid::VIDEODEC_INIT_LIBRARY_WITH_UNMAP_MEM => {
            cont!(avcdec::videodec_init_library_with_unmap_mem(ctx, st))
        }
        vd_nid::VIDEODEC_TERM_LIBRARY => cont!(avcdec::videodec_term_library(ctx, st)),
        vd_nid::AVCDEC_QUERY_DECODER_MEM_SIZE => {
            cont!(avcdec::avcdec_query_decoder_mem_size(ctx, st))
        }
        vd_nid::AVCDEC_CREATE_DECODER => cont!(avcdec::avcdec_create_decoder(ctx, st)),
        vd_nid::AVCDEC_DELETE_DECODER => cont!(avcdec::avcdec_delete_decoder(ctx, st)),
        vd_nid::AVCDEC_DECODE_AVAILABLE_SIZE => cont!(avcdec::avcdec_decode_available_size(ctx, st)),
        // NOT `cont!`: a decode that produced nothing parks its caller, which is what lets
        // a browser's decoder answer at all. See `avcdec::avcdec_decode`.
        vd_nid::AVCDEC_DECODE => avcdec::avcdec_decode(ctx, st),
        vd_nid::AVCDEC_DECODE_STOP => cont!(avcdec::avcdec_decode_stop(ctx, st)),
        vd_nid::AVCDEC_DECODE_FLUSH => cont!(avcdec::avcdec_decode_flush(ctx, st)),
        // SceAudiodec: a movie's sound. Every one of these is synchronous - the decoding
        // itself happened when the demuxer handed the unit over, so nothing here waits.
        avp_nid::INIT => cont!(avplayer::init(ctx, st)),
        avp_nid::ADD_SOURCE => cont!(avplayer::add_source(ctx, st)),
        avp_nid::START => cont!(avplayer::start(ctx, st)),
        avp_nid::STOP => cont!(avplayer::stop(ctx, st)),
        avp_nid::PAUSE => cont!(avplayer::pause(ctx, st)),
        avp_nid::RESUME => cont!(avplayer::resume(ctx, st)),
        avp_nid::CLOSE => cont!(avplayer::close(ctx, st)),
        avp_nid::IS_ACTIVE => cont!(avplayer::is_active(ctx, st)),
        avp_nid::CURRENT_TIME => cont!(avplayer::current_time(ctx, st)),
        avp_nid::JUMP_TO_TIME => cont!(avplayer::jump_to_time(ctx, st)),
        avp_nid::SET_LOOPING => cont!(avplayer::set_looping(ctx, st)),
        avp_nid::STREAM_COUNT => cont!(avplayer::stream_count(ctx, st)),
        avp_nid::GET_STREAM_INFO => cont!(avplayer::get_stream_info(ctx, st)),
        avp_nid::ENABLE_STREAM => cont!(avplayer::enable_stream(ctx, st)),
        avp_nid::DISABLE_STREAM => cont!(avplayer::disable_stream(ctx, st)),
        avp_nid::GET_VIDEO_DATA => cont!(avplayer::get_video_data(ctx, st)),
        avp_nid::GET_AUDIO_DATA => cont!(avplayer::get_audio_data(ctx, st)),
        ad_nid::GET_CONTEXT_SIZE => cont!(audiodec::audiodec_get_context_size(ctx, st)),
        ad_nid::CREATE_DECODER_EXTERNAL => {
            cont!(audiodec::audiodec_create_decoder_external(ctx, st))
        }
        ad_nid::DECODE => cont!(audiodec::audiodec_decode(ctx, st)),
        ad_nid::DECODE_N_FRAMES => cont!(audiodec::audiodec_decode_n_frames(ctx, st)),
        // The AT9 family: the title's own stream, decoded synchronously in the call.
        ad_nid::INIT_LIBRARY => cont!(audiodec::audiodec_init_library(ctx, st)),
        ad_nid::TERM_LIBRARY => cont!(audiodec::audiodec_term_library(ctx, st)),
        ad_nid::CREATE_DECODER => cont!(audiodec::audiodec_create_decoder(ctx, st)),
        ad_nid::DELETE_DECODER => cont!(audiodec::audiodec_delete_decoder(ctx, st)),
        ad_nid::CLEAR_CONTEXT => cont!(audiodec::audiodec_clear_context(ctx, st)),
        ad_nid::GET_INTERNAL_ERROR => cont!(audiodec::audiodec_get_internal_error(ctx, st)),
        ad_nid::DELETE_DECODER_EXTERNAL => {
            cont!(audiodec::audiodec_delete_decoder_external(ctx, st))
        }
        vd_nid::CODEC_ENGINE_OPEN_UNMAP_MEM_BLOCK => {
            cont!(avcdec::codec_engine_open_unmap_mem_block(ctx, st))
        }
        vd_nid::CODEC_ENGINE_CLOSE_UNMAP_MEM_BLOCK => {
            cont!(avcdec::codec_engine_close_unmap_mem_block(ctx, st))
        }
        vd_nid::CODEC_ENGINE_ALLOC_MEMORY_FROM_UNMAP_MEM_BLOCK => {
            cont!(avcdec::codec_engine_alloc_memory_from_unmap_mem_block(ctx, st))
        }
        vd_nid::CODEC_ENGINE_FREE_MEMORY_FROM_UNMAP_MEM_BLOCK => {
            cont!(avcdec::codec_engine_free_memory_from_unmap_mem_block(ctx, st))
        }
        sv_nid::NP_TROPHY_CREATE_CONTEXT => cont!(services::np_trophy_create_context(ctx, st)),
        sv_nid::NP_TROPHY_DESTROY_CONTEXT => cont!(services::np_trophy_destroy_context(ctx, st)),
        sv_nid::NP_TROPHY_CREATE_HANDLE => cont!(services::np_trophy_create_handle(ctx, st)),
        sv_nid::NP_TROPHY_GET_GAME_INFO => cont!(services::np_trophy_get_game_info(ctx, st)),
        sv_nid::NP_TROPHY_GET_GAME_ICON => cont!(services::np_trophy_get_game_icon(ctx, st)),
        sv_nid::NP_TROPHY_GET_GROUP_INFO => cont!(services::np_trophy_get_group_info(ctx, st)),
        sv_nid::NP_TROPHY_GET_GROUP_ICON => cont!(services::np_trophy_get_group_icon(ctx, st)),
        sv_nid::NP_TROPHY_GET_TROPHY_INFO => cont!(services::np_trophy_get_trophy_info(ctx, st)),
        sv_nid::NP_TROPHY_GET_TROPHY_ICON => cont!(services::np_trophy_get_trophy_icon(ctx, st)),
        sv_nid::NP_TROPHY_GET_TROPHY_UNLOCK_STATE => cont!(services::np_trophy_get_trophy_unlock_state(ctx, st)),
        sv_nid::NP_TROPHY_UNLOCK_TROPHY => cont!(services::np_trophy_unlock_trophy(ctx, st)),
        // The trophy-setup dialog's result read (zeroed result = OK), like the other
        // dialog GetResult calls.
        sv_nid::NP_TROPHY_SETUP_DIALOG_GET_RESULT => cont!(services::dialog_ok(ctx, st)),
        // SceSystemGesture: all 17 functions of the library - a primitive layer fed the
        // title's own SceTouchData, and tap / drag / hold / pinch recognizers whose state
        // lives in the guest's recognizer blocks. See `vita::gesture` for where each
        // argument shape and layout comes from, and which model values are not established.
        sv_nid::SYSTEM_GESTURE_INIT_PRIMITIVE_TOUCH_RECOGNIZER => {
            cont!(gesture::init_primitive_touch_recognizer(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_FINALIZE_PRIMITIVE_TOUCH_RECOGNIZER => {
            cont!(gesture::finalize_primitive_touch_recognizer(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_RESET_PRIMITIVE_TOUCH_RECOGNIZER => {
            cont!(gesture::reset_primitive_touch_recognizer(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENTS => cont!(gesture::get_primitive_touch_events(ctx, st)),
        sv_nid::SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENTS_COUNT => {
            cont!(gesture::get_primitive_touch_events_count(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENT_BY_INDEX => {
            cont!(gesture::get_primitive_touch_event_by_index(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_CREATE_TOUCH_RECOGNIZER => {
            cont!(gesture::create_touch_recognizer(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_UPDATE_PRIMITIVE_TOUCH_RECOGNIZER => {
            cont!(gesture::update_primitive_touch_recognizer(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_UPDATE_TOUCH_RECOGNIZER => {
            cont!(gesture::update_touch_recognizer(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_GET_TOUCH_EVENTS_COUNT => {
            cont!(gesture::get_touch_events_count(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_GET_TOUCH_EVENT_BY_INDEX => {
            cont!(gesture::get_touch_event_by_index(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_GET_TOUCH_EVENTS => cont!(gesture::get_touch_events(ctx, st)),
        sv_nid::SYSTEM_GESTURE_UPDATE_TOUCH_RECOGNIZER_RECTANGLE => {
            cont!(gesture::update_touch_recognizer_rectangle(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_GET_TOUCH_EVENT_BY_EVENT_ID => {
            cont!(gesture::get_touch_event_by_event_id(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_GET_TOUCH_RECOGNIZER_INFORMATION => {
            cont!(gesture::get_touch_recognizer_information(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_RESET_TOUCH_RECOGNIZER => {
            cont!(gesture::reset_touch_recognizer(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENT_BY_PRIMITIVE_ID => {
            cont!(gesture::get_primitive_touch_event_by_primitive_id(ctx, st))
        }
        // SceCamera: no camera is attached to this host, and every entry point says so
        // with the API's own SCE_CAMERA_ERROR_NOT_MOUNTED / _NOT_OPEN. See `vita::camera`.
        // SceJpegEnc: context setup is real; Encode/Csc are left to the hard-fail
        // because there is no honest way to hand back a JPEG that was never encoded.
        sv_nid::JPEG_INIT_MJPEG => cont!(jpeg::init_mjpeg(ctx, st)),
        sv_nid::JPEG_INIT_MJPEG_WITH_PARAM => cont!(jpeg::init_mjpeg_with_param(ctx, st)),
        sv_nid::JPEG_FINISH_MJPEG => cont!(jpeg::finish_mjpeg(ctx, st)),
        sv_nid::JPEG_GET_OUTPUT_INFO => cont!(jpeg::get_output_info(ctx, st)),
        sv_nid::JPEG_DECODE_MJPEG_YCBCR => cont!(jpeg::decode_mjpeg_ycbcr(ctx, st)),
        sv_nid::JPEG_DECODE_MJPEG => cont!(jpeg::decode_mjpeg(ctx, st)),
        sv_nid::JPEG_MJPEG_CSC => cont!(jpeg::mjpeg_csc(ctx, st)),
        sv_nid::JPEG_CSC => cont!(jpeg::plain_csc(ctx, st)),
        sv_nid::JPEGENC_GET_CONTEXT_SIZE => cont!(jpegenc::get_context_size(ctx, st)),
        sv_nid::JPEGENC_INIT => cont!(jpegenc::init(ctx, st)),
        sv_nid::JPEGENC_CSC => cont!(jpegenc::csc(ctx, st)),
        sv_nid::JPEGENC_ENCODE => cont!(jpegenc::encode(ctx, st)),
        sv_nid::JPEGENC_INIT_WITH_PARAM => cont!(jpegenc::init_with_param(ctx, st)),
        sv_nid::JPEGENC_SET_HEADER_MODE => cont!(jpegenc::set_header_mode(ctx, st)),
        sv_nid::JPEGENC_END => cont!(jpegenc::end(ctx, st)),
        sv_nid::JPEGENC_SET_OUTPUT_ADDR => cont!(jpegenc::set_output_addr(ctx, st)),
        sv_nid::JPEGENC_SET_COMPRESSION_RATIO => cont!(jpegenc::set_compression_ratio(ctx, st)),
        sv_nid::JPEGENC_SET_VALID_REGION => cont!(jpegenc::set_valid_region(ctx, st)),
        sv_nid::CAMERA_OPEN => cont!(camera::open(ctx, st)),
        sv_nid::CAMERA_CLOSE => cont!(camera::close(ctx, st)),
        sv_nid::CAMERA_START => cont!(camera::start(ctx, st)),
        sv_nid::CAMERA_STOP => cont!(camera::stop(ctx, st)),
        sv_nid::CAMERA_READ => cont!(camera::read(ctx, st)),
        sv_nid::CAMERA_GET_REVERSE => cont!(camera::get_reverse(ctx, st)),
        sv_nid::CAMERA_SET_REVERSE => cont!(camera::set_reverse(ctx, st)),
        sv_nid::CAMERA_SET_BACKLIGHT => cont!(camera::set_backlight(ctx, st)),
        sv_nid::CAMERA_SET_WHITE_BALANCE => cont!(camera::set_white_balance(ctx, st)),
        sv_nid::CAMERA_IS_ACTIVE => cont!(camera::is_active(ctx, st)),
        sv_nid::CAMERA_GET_ANTI_FLICKER
        | sv_nid::CAMERA_GET_AUTO_CONTROL_HOLD
        | sv_nid::CAMERA_GET_BACKLIGHT
        | sv_nid::CAMERA_GET_BRIGHTNESS
        | sv_nid::CAMERA_GET_CONTRAST
        | sv_nid::CAMERA_GET_DEVICE_LOCATION
        | sv_nid::CAMERA_GET_EV
        | sv_nid::CAMERA_GET_EFFECT
        | sv_nid::CAMERA_GET_EXPOSURE_CEILING
        | sv_nid::CAMERA_GET_GAIN
        | sv_nid::CAMERA_GET_ISO
        | sv_nid::CAMERA_GET_IMAGE_QUALITY
        | sv_nid::CAMERA_GET_NIGHTMODE
        | sv_nid::CAMERA_GET_NOISE_REDUCTION
        | sv_nid::CAMERA_GET_SATURATION
        | sv_nid::CAMERA_GET_SHARPNESS
        | sv_nid::CAMERA_GET_SHARPNESS_OFF
        | sv_nid::CAMERA_GET_WHITE_BALANCE
        | sv_nid::CAMERA_GET_ZOOM => cont!(camera::get_setting(ctx, st)),
        sv_nid::CAMERA_SET_ANTI_FLICKER
        | sv_nid::CAMERA_SET_AUTO_CONTROL_HOLD
        | sv_nid::CAMERA_SET_BRIGHTNESS
        | sv_nid::CAMERA_SET_CONTRAST
        | sv_nid::CAMERA_SET_EV
        | sv_nid::CAMERA_SET_EFFECT
        | sv_nid::CAMERA_SET_EXPOSURE_CEILING
        | sv_nid::CAMERA_SET_GAIN
        | sv_nid::CAMERA_SET_ISO
        | sv_nid::CAMERA_SET_IMAGE_QUALITY
        | sv_nid::CAMERA_SET_NIGHTMODE
        | sv_nid::CAMERA_SET_NOISE_REDUCTION
        | sv_nid::CAMERA_SET_SATURATION
        | sv_nid::CAMERA_SET_SHARPNESS
        | sv_nid::CAMERA_SET_SHARPNESS_OFF
        | sv_nid::CAMERA_SET_ZOOM => cont!(camera::set_setting(ctx, st)),
        // SceLibLocation: the positioning service, served from the host's own provider
        // through the `World` seam (see `vita::location`).
        sv_nid::LOCATION_OPEN => cont!(location::open(ctx, st)),
        sv_nid::LOCATION_CLOSE => cont!(location::close(ctx, st)),
        sv_nid::LOCATION_REOPEN => cont!(location::reopen(ctx, st)),
        sv_nid::LOCATION_GET_METHOD => cont!(location::get_method(ctx, st)),
        sv_nid::LOCATION_CONFIRM => cont!(location::confirm(ctx, st)),
        sv_nid::LOCATION_CONFIRM_GET_STATUS => cont!(location::confirm_get_status(ctx, st)),
        sv_nid::LOCATION_CONFIRM_GET_RESULT => cont!(location::confirm_get_result(ctx, st)),
        sv_nid::LOCATION_CONFIRM_ABORT => cont!(location::confirm_abort(ctx, st)),
        sv_nid::LOCATION_GET_LOCATION => cont!(location::get_location(ctx, st)),
        sv_nid::LOCATION_GET_LOCATION_WITH_TIMEOUT => {
            cont!(location::get_location_with_timeout(ctx, st))
        }
        sv_nid::LOCATION_CANCEL_GET_LOCATION => cont!(location::cancel_get_location(ctx, st)),
        sv_nid::LOCATION_GET_HEADING => cont!(location::get_heading(ctx, st)),
        sv_nid::LOCATION_GET_PERMISSION => cont!(location::get_permission(ctx, st)),
        sv_nid::LOCATION_DENY_APPLICATION => cont!(location::deny_application(ctx, st)),
        sv_nid::LOCATION_INIT => cont!(location::init(ctx, st)),
        sv_nid::LOCATION_TERM => cont!(location::term(ctx, st)),
        sv_nid::LOCATION_SET_THREAD_PARAMETER => cont!(location::set_thread_parameter(ctx, st)),
        sv_nid::TOUCH_SET_SAMPLING_STATE => cont!(touch::set_sampling_state(ctx, st)),
        sv_nid::TOUCH_ENABLE_TOUCH_FORCE => cont!(touch::enable_touch_force(ctx, st)),
        sv_nid::TOUCH_GET_SAMPLING_STATE => cont!(touch::get_sampling_state(ctx, st)),
        sv_nid::TOUCH_READ => cont!(touch::read(ctx, st)),
        sv_nid::TOUCH_PEEK => cont!(touch::peek(ctx, st)),
        sv_nid::TOUCH_GET_PANEL_INFO => cont!(touch::get_panel_info(ctx, st)),
        // No online account off-console: identity calls report signed-out so the
        // title takes its offline path instead of dereferencing a null identity.
        // sceNpManagerGetAccountRegion is an account-identity query (account
        // country + language); with no account off-console the faithful signal is
        // signed-out, same as GetNpId, not a fabricated region.
        //
        // >>> IN THE MANAGER'S OWN CODE. The NP manager answers a console with no account with
        // its own "not signed up" error; this group used to answer with another library's code
        // (an NP-utility "invalid id"), which a title does not read as signed out. MEASURED: a
        // title's hub keys its owner check on the local identity and, given the foreign code,
        // silently dropped every tap on the screen it asks the player to tap.
        sv_nid::NP_MANAGER_GET_NP_ID
        | sv_nid::NP_MANAGER_GET_ACCOUNT_REGION
        | sv_nid::NP_MANAGER_GET_CONTENT_RATING_FLAG
        | sv_nid::NP_MANAGER_GET_CHAT_RESTRICTION_FLAG
        | sv_nid::NP_MANAGER_GET_CACHED_PARAM => cont!(ctx.ret(services::NP_MANAGER_ERROR_SIGNOUT as u32)),
        // Every library below answers a console with no account in ITS OWN block's sign-in
        // code, never another library's: a title tests the code its library documents, and a
        // foreign one reads as some other failure (see the manager group above).
        //
        // SceNpMatching2, the lobby/room surface: everything hangs off a context that has to
        // be bound to a signed-in account, and that creation already fails here - so every
        // call below is reached either with no context at all or with one the title only
        // thinks it has. Reporting the same signed-out cause is what tells it which, where a
        // per-call "bad id" would read as a retryable mistake in its own bookkeeping.
        //
        // The teardown calls are NOT in this group: see the success group below for why
        // destroying something that was never created still succeeds. (The local wiki has no
        // matching2 block; NOT_NP_SIGN_IN's value is from a public Vita error-name list.)
        sv_nid::NP_MATCHING2_CREATE_CONTEXT
        | sv_nid::NP_MATCHING2_CONTEXT_START
        | sv_nid::NP_MATCHING2_REGISTER_CONTEXT_CALLBACK
        | sv_nid::NP_MATCHING2_REGISTER_ROOM_EVENT_CALLBACK
        | sv_nid::NP_MATCHING2_REGISTER_ROOM_MESSAGE_CALLBACK
        | sv_nid::NP_MATCHING2_SET_DEFAULT_REQUEST_OPT_PARAM
        | sv_nid::NP_MATCHING2_GET_SERVER_LOCAL
        | sv_nid::NP_MATCHING2_GET_WORLD_INFO_LIST
        | sv_nid::NP_MATCHING2_SEARCH_ROOM
        | sv_nid::NP_MATCHING2_CREATE_JOIN_ROOM
        | sv_nid::NP_MATCHING2_JOIN_ROOM
        | sv_nid::NP_MATCHING2_SEND_ROOM_MESSAGE
        // The rest of the room surface: each names a room, and most a member of it, that only
        // a context bound to an account could have joined - LEAVE included, since it is a
        // request to the server like the join it undoes, not a local release.
        | sv_nid::NP_MATCHING2_LEAVE_ROOM
        | sv_nid::NP_MATCHING2_GRANT_ROOM_OWNER
        | sv_nid::NP_MATCHING2_KICKOUT_ROOM_MEMBER
        | sv_nid::NP_MATCHING2_GET_ROOM_DATA_EXTERNAL_LIST
        | sv_nid::NP_MATCHING2_SET_ROOM_DATA_EXTERNAL
        | sv_nid::NP_MATCHING2_SET_ROOM_DATA_INTERNAL
        | sv_nid::NP_MATCHING2_SET_ROOM_MEMBER_DATA_INTERNAL
        // Signaling over a context: its callback is registered against the context, and a
        // connection's status or info is asked of a member of a room - neither exists.
        | sv_nid::NP_MATCHING2_REGISTER_SIGNALING_CALLBACK
        | sv_nid::NP_MATCHING2_SIGNALING_GET_CONNECTION_STATUS
        | sv_nid::NP_MATCHING2_SIGNALING_GET_CONNECTION_INFO => {
            cont!(ctx.ret(services::NP_MATCHING2_ERROR_NOT_NP_SIGN_IN as u32))
        }
        // The two matching2 calls that need NO context: the pool `Init` was handed, and this
        // console's own signaling addresses - the second needing a network that is down.
        sv_nid::NP_MATCHING2_INIT => cont!(np::matching2_init(ctx, st)),
        sv_nid::NP_MATCHING2_TERM => cont!(np::matching2_term(ctx, st)),
        sv_nid::NP_MATCHING2_GET_MEMORY_INFO => cont!(np::matching2_get_memory_info(ctx, st)),
        sv_nid::NP_MATCHING2_SIGNALING_GET_LOCAL_NET_INFO => {
            cont!(np::matching2_signaling_get_local_net_info(ctx, st))
        }
        // SceNpScore's and SceNpTus's request surface: the community libraries, whose block's
        // one sign-in code is NO_LOGIN. Same context reasoning as matching2 above.
        sv_nid::NP_TUS_CREATE_REQUEST
        // A TUS title context is bound to the signed-in user's own NpId, as NpScore's is;
        // the data reads and writes go to the server, and the poll has no accepted request
        // to report on.
        | sv_nid::NP_TUS_CREATE_TITLE_CTX
        | sv_nid::NP_TUS_GET_DATA_ASYNC
        | sv_nid::NP_TUS_SET_DATA_ASYNC
        | sv_nid::NP_TUS_POLL_ASYNC
        | sv_nid::NP_SCORE_CREATE_TITLE_CTX
        | sv_nid::NP_SCORE_CREATE_REQUEST
        | sv_nid::NP_SCORE_RECORD_SCORE
        | sv_nid::NP_SCORE_RECORD_SCORE_ASYNC
        | sv_nid::NP_SCORE_GET_RANKING_BY_RANGE
        | sv_nid::NP_SCORE_GET_RANKING_BY_RANGE_ASYNC
        | sv_nid::NP_SCORE_GET_RANKING_BY_NP_ID
        | sv_nid::NP_SCORE_GET_RANKING_BY_NP_ID_ASYNC
        // The async poll: no request was ever accepted, so there is no operation whose
        // completion this could report.
        | sv_nid::NP_SCORE_POLL_ASYNC => cont!(ctx.ret(np::COMMUNITY_ERROR_NO_LOGIN as u32)),
        // `SendInGameDataMessage` needs a session to send over: the basic library's own
        // SIGNED_OUT.
        sv_nid::NP_BASIC_SEND_IN_GAME_DATA_MESSAGE => cont!(ctx.ret(np::BASIC_ERROR_SIGNED_OUT as u32)),
        // ...as does answering a friend's request to join: the response goes to that friend
        // over PSN. (No request can ever arrive for it to answer - see the handler below.)
        np_nid::NP_BASIC_JOIN_GAME_ACK_RESPONSE_SEND => {
            cont!(ctx.ret(np::BASIC_ERROR_SIGNED_OUT as u32))
        }
        // SceNpPartyGameUtil: the system voice party, which runs over PSN. Signed out the
        // console is in no party, so every query about one - its state, its members, a
        // member's details or voice - answers the library's no-party code, the one the
        // calling titles themselves test for.
        party_nid::GET_STATE
        | party_nid::GET_MEMBERS
        | party_nid::GET_MEMBER_INFO
        | party_nid::GET_MEMBER_VOICE_INFO => cont!(ctx.ret(np::PARTY_ERROR_NOT_IN_PARTY as u32)),
        // ...while bringing the library up and down, registering the event handlers and
        // pumping them are local and succeed: the handlers are simply never called, because
        // no party event can happen to a console that is in no party.
        party_nid::INIT | party_nid::TERM | party_nid::REGISTER_HANDLER | party_nid::CHECK_CALLBACK => {
            cont!(ctx.ret(0))
        }
        np_nid::NP_BASIC_REGISTER_JOIN_GAME_ACK_HANDLER => {
            cont!(np::basic_register_join_game_ack_handler(ctx, st))
        }
        np_nid::NP_BASIC_UNREGISTER_JOIN_GAME_ACK_HANDLER => {
            cont!(np::basic_unregister_join_game_ack_handler(ctx, st))
        }
        // SceNpMessage has no error block of its own. Syncing needs the account's inbox, and a
        // message's ATTACHMENT can only exist on a message, of which there are none: what is
        // missing is the account, so the answer is the manager's.
        sv_nid::NP_MESSAGE_SYNC_MESSAGE
        | sv_nid::NP_MESSAGE_GET_ATTACHED_DATA
        | sv_nid::NP_MESSAGE_SET_ATTACHED_DATA_USED_FLAG => {
            cont!(ctx.ret(services::NP_MANAGER_ERROR_SIGNOUT as u32))
        }
        // SceNpCommerce2's store surface: every call needs a session with the store, a request
        // over it, or a result only a reply can fill - so each reports the library's own
        // NOT_SIGNIN, the answer for a console not signed in to PlayStation Network. The two
        // `Init*Result` calls take a REQUEST id, and no request is ever accepted; the four
        // accessors would hand back pointers into a product record no fetch ever filled, and a
        // fabricated one would be an invented store listing.
        sv_nid::NP_COMMERCE2_GET_PRICE
        | sv_nid::NP_COMMERCE2_START_EMPTY_STORE_CHECK
        | sv_nid::NP_COMMERCE2_CREATE_SESSION_GET_RESULT
        | sv_nid::NP_COMMERCE2_GET_SESSION_INFO
        | sv_nid::NP_COMMERCE2_GET_PRODUCT_INFO_CREATE_REQ
        | sv_nid::NP_COMMERCE2_GET_PRODUCT_INFO_START
        | sv_nid::NP_COMMERCE2_GET_PRODUCT_INFO_GET_RESULT
        | sv_nid::NP_COMMERCE2_GET_PRODUCT_INFO_LIST_CREATE_REQ
        | sv_nid::NP_COMMERCE2_GET_PRODUCT_INFO_LIST_START
        | sv_nid::NP_COMMERCE2_GET_PRODUCT_INFO_LIST_GET_RESULT
        | sv_nid::NP_COMMERCE2_INIT_GET_PRODUCT_INFO_RESULT
        | sv_nid::NP_COMMERCE2_INIT_GET_PRODUCT_INFO_LIST_RESULT
        | sv_nid::NP_COMMERCE2_GET_GAME_PRODUCT_INFO
        | sv_nid::NP_COMMERCE2_GET_GAME_PRODUCT_INFO_FROM_GET_PRODUCT_INFO_LIST_RESULT
        | sv_nid::NP_COMMERCE2_GET_GAME_SKU_INFO_FROM_GAME_PRODUCT_INFO
        => cont!(ctx.ret(np::COMMERCE2_ERROR_NOT_SIGNIN as u32)),
        sv_nid::NET_GET_MAC_ADDRESS => cont!(services::net_get_mac_address(ctx, st)),
        // Everything else here is an init/register that simply succeeds offline.
        sv_nid::NET_CTL_INIT
        | sv_nid::NP_INIT
        | sv_nid::NP_BASIC_INIT
        | sv_nid::NP_BASIC_REGISTER_HANDLER
        // NpBasic per-frame pump: no presence/friend events exist off-console.
        | sv_nid::NP_BASIC_CHECK_CALLBACK
        | sv_nid::ULOBJ_REGISTER_PROTOCOL_REVISION
        | sv_nid::APPUTIL_INIT
        | sv_nid::NP_SCORE_INIT
        // Tearing down the ranking library: there is nothing behind it off-console, so a
        // term has nothing to fail at. Titles reach this from their own no-network cleanup
        // path (which is where `sceNetCtlInetGetInfo` reporting NOT_CONNECTED sends them).
        | sv_nid::NP_SCORE_TERM
        // The rest of the shell side that has nothing to do: the event library and the package
        // installer's own setup, the internal modules (linked in like every other), the music
        // folder (`ux0:` is always mounted), SQLite's allocator hook, and the column readers,
        // whose documented answer without a row is NULL and 0.
        | sv_nid::SHELL_UTIL_INIT_EVENTS
        | sv_nid::PROMOTER_UTILITY_INIT
        | sv_nid::PROMOTER_UTILITY_EXIT
        | sv_nid::SYSMODULE_LOAD_MODULE_INTERNAL
        | sv_nid::SYSMODULE_LOAD_MODULE_INTERNAL_WITH_ARG
        | sv_nid::SYSMODULE_UNLOAD_MODULE_INTERNAL
        | sv_nid::SYSMODULE_UNLOAD_MODULE_INTERNAL_WITH_ARG
        | sv_nid::APPUTIL_MUSIC_MOUNT
        | sv_nid::SQLITE_CONFIG_MALLOC_METHODS
        | sv_nid::SQLITE3_COLUMN_TEXT
        | sv_nid::SQLITE3_COLUMN_INT
        // The requested module is already linked into the image, so a load succeeds.
        | sv_nid::SYSMODULE_LOAD_MODULE
        // SceAppMgr: claim the shared background-music port. On the console this
        // arbitrates against the system's own music player; nothing else is playing
        // here, so the claim is granted. `sceAudioOut` opening a BGM-type port is what
        // actually produces sound (see `vita::audio`), and that is independent of this.
        | sv_nid::APPMGR_ACQUIRE_BGM_PORT
        // ... and releasing it again. Nothing was taken from anyone, so nothing has to be
        // handed back; what matters is that the pair is symmetric, since a title that is
        // told the acquire worked will release it later.
        | sv_nid::APPMGR_RELEASE_BGM_PORT
        // ScePerf/Razor: a marker packet for the CPU profiler's timeline. No profiler is
        // attached and there is no capture buffer to append to, so the packet has nowhere
        // to go - which is exactly the retail case the call is written to survive.
        | sv_nid::RAZOR_CPU_WRITE_FIBER_ULT_PKT
        // SceUlobjDbg: the ULT runtime announcing its objects to a debugger, and taking
        // the announcement back. READ OFF THE TWO CALL SITES, which are the only ones in
        // any module here: `libult.suprx` calls the first at the end of building its
        // object array (`f(pool, 1, pool+0x38)`) and the second on teardown, one argument,
        // an object handle read from `[obj+0x38]`. BOTH DISCARD THE RESULT - the register
        // site's `r0` is overwritten by the next instruction and so is the unregister's -
        // so the call cannot be observed to fail, and with no debugger attached there is
        // no object table to announce into. That makes this a genuine nothing-to-do, not a
        // skipped step: the same position as the Razor packet above.
        | sv_nid::ULOBJ_DBG_REGISTER
        | sv_nid::ULOBJ_DBG_UNREGISTER
        // SceScreenShot: nothing to capture off-console.
        | sv_nid::SCREENSHOT_DISABLE
        | sv_nid::SCREENSHOT_ENABLE
        | sv_nid::SCREENSHOT_SET_PARAM
        | sv_nid::SCREENSHOT_SET_OVERLAY_IMAGE
        // SceNpTrophy init/term and handle lifetime: a handle only scopes an async
        // operation, and every query here completes synchronously, so there is nothing
        // for destroy/abort to cancel.
        | sv_nid::NP_TROPHY_INIT
        | sv_nid::NP_TROPHY_TERM
        | sv_nid::NP_TROPHY_DESTROY_HANDLE
        | sv_nid::NP_TROPHY_ABORT_HANDLE
        | sv_nid::NP_ACTIVITY_INIT
        | sv_nid::NP_AUTH_INIT
        | sv_nid::NP_TUS_INIT
        | sv_nid::NP_MESSAGE_INIT_WITH_PARAM
        // The paramless spelling of the same init, a separate NID a title may link instead.
        | sv_nid::NP_MESSAGE_INIT
        | sv_nid::NP_MESSAGE_TERM
        // SceNpCommerce2 TEARDOWN, for the reason the rest of the online stack's teardown
        // succeeds: destroying a context, a request or a result that was never filled
        // against a server still releases the local object, and a title unwinding after
        // being told the store is unreachable must not be handed a second error on the way
        // out.
        | sv_nid::NP_COMMERCE2_TERM
        | sv_nid::NP_COMMERCE2_DESTROY_CTX
        | sv_nid::NP_COMMERCE2_DESTROY_REQ
        | sv_nid::NP_COMMERCE2_DESTROY_GET_PRODUCT_INFO_RESULT
        // Matching2 / NpScore TEARDOWN, for the same reason the rest of the online stack's
        // teardown succeeds: nothing was created, so there is nothing that can fail to be
        // released, and a title unwinding after its offline path found no service must not
        // be handed an error on the way out.
        | sv_nid::NP_MATCHING2_DESTROY_CONTEXT
        | sv_nid::NP_MATCHING2_CONTEXT_STOP
        | sv_nid::NP_MATCHING2_ABORT_CONTEXT_START
        | sv_nid::NP_SCORE_DELETE_REQUEST
        // NpTus's request teardown, for the same reason as NpScore's beside it.
        | sv_nid::NP_TUS_DELETE_REQUEST
        | sv_nid::NP_TUS_ABORT_REQUEST
        // SceAppMgr: whether the SYSTEM may warn the player when the network drops during this
        // title. A permission handed to the system's own UI, with no getter and nothing the
        // title can read back; the network never comes up here, so there is no disconnection
        // for any warning to report either way.
        | sv_nid::APP_MGR_SET_NETWORK_DISCONNECTION_WARNING_DIALOG_STATE
        // Aborting a request is teardown too: no operation was ever accepted, so there is
        // nothing outstanding to cancel, and the abort a title issues while unwinding succeeds.
        | sv_nid::NP_SCORE_ABORT_REQUEST
        // Online-stack TEARDOWN. A title that finds itself offline unwinds the whole
        // stack it brought up; terminating a subsystem with no backing service, and
        // unregistering a callback that never fired, genuinely succeed.
        | sv_nid::NP_TERM
        | sv_nid::NP_UNREGISTER_SERVICE_STATE_CALLBACK
        | sv_nid::NP_BASIC_TERM
        | sv_nid::NP_ACTIVITY_TERM
        | sv_nid::NP_AUTH_TERM
        | sv_nid::NP_TUS_TERM
        | sv_nid::NP_TUS_DELETE_TITLE_CTX
        | sv_nid::NP_SCORE_DELETE_TITLE_CTX
        | sv_nid::NET_CTL_TERM
        | sv_nid::NET_CTL_INET_UNREGISTER_CALLBACK
        | sv_nid::NETCTL_ADHOC_UNREGISTER_CALLBACK
        | sv_nid::SYSMODULE_UNLOAD_MODULE
        | sv_nid::APPUTIL_SHUTDOWN
        | sv_nid::NP_COMMERCE2_INIT
        // SceNpCommerce2 context/request creation: local handle setup that succeeds; the
        // actual store fetch has no server to reach off-console and returns no content.
        | sv_nid::NP_COMMERCE2_CREATE_CTX
        | sv_nid::NP_COMMERCE2_CREATE_SESSION_CREATE_REQ
        | sv_nid::NP_COMMERCE2_CREATE_SESSION_START
        | sv_nid::NP_SNS_FACEBOOK_INIT
        // Device services: motion sampling, ad-hoc power/config. LOCATION_INIT moved
        // out of this group when SceLibLocation got a real implementation - it now has
        // a dedicated arm above, alongside the rest of its family.
        // Motion sampling: the enable is a statement, not a query, and this engine's
        // motion state is the same at-rest pose whether sampling is on or not.
        // MOTION_MAGNETOMETER_ON/OFF moved OUT of this group when
        // `sceMotionGetMagnetometerState` arrived: once something reads the bit back, an
        // accepted no-op stops being harmless and starts being a contradiction.
        | sv_nid::MOTION_START_SAMPLING
        | sv_nid::MOTION_STOP_SAMPLING
        | sv_nid::POWER_SET_CONFIGURATION_MODE
        // Shared dialog config accepted for every family.
        | sv_nid::COMMON_DIALOG_SET_CONFIG_PARAM
        // SceLiveArea: the app's home-screen tile. No home screen exists off-console,
        // so a frame update is an accepted no-op (the async variant has no completion
        // to deliver - there is no LiveArea state that changes).
        | sv_nid::LIVE_AREA_UPDATE_FRAME_ASYNC
        | sv_nid::LIVE_AREA_UPDATE_FRAME_SYNC
        // Unnamed exports absent from every vita-headers revision, serviced as an
        // offline no-op success so they are handled rather than left as gaps.
        | sv_nid::NEAR_UTIL_UNKNOWN_A412E9CA
        | sv_nid::NEAR_UTIL_UNKNOWN_49A97D5F
        | sv_nid::NEAR_UTIL_UNKNOWN_1AA394BA
        | sv_nid::NEAR_UTIL_UNKNOWN_1AE3EC1C
        | sv_nid::NEAR_UTIL_UNKNOWN_69EE6FB3
        | sv_nid::NEAR_UTIL_UNKNOWN_76C4807C
        | sv_nid::NEAR_UTIL_UNKNOWN_8095FDEF
        | sv_nid::NEAR_UTIL_UNKNOWN_88540CEC
        | sv_nid::NEAR_UTIL_UNKNOWN_9B3F2DCE
        | sv_nid::NEAR_UTIL_UNKNOWN_9FB9277B
        | sv_nid::NEAR_UTIL_UNKNOWN_BF2BBE1F
        | sv_nid::NEAR_UTIL_UNKNOWN_CA742B97
        | sv_nid::NEAR_UTIL_UNKNOWN_E608000B
        | lk_nid::UNKNOWN_023EAA62 => cont!(ctx.ret(0)),

        // --- SceCommonDialog: system dialogs complete instantly offline ---------
        // The NP profile card and the photo picker. Both are pure UI over something
        // this host does not have - an account and a network for one, a photo library
        // for the other - so both open, complete immediately having shown nothing, and
        // report a result of "nothing chosen". That is the same shape every other family
        // here takes, and it is a path the title already handles: a user can always
        // dismiss either dialog without picking anything.
        sv_nid::NP_PROFILE_DIALOG_INIT => {
            cont!(services::dialog_init(ctx, st, services::DialogFamily::NpProfile))
        }
        sv_nid::NP_PROFILE_DIALOG_GET_STATUS => {
            cont!(services::dialog_get_status(ctx, st, services::DialogFamily::NpProfile))
        }
        sv_nid::NP_PROFILE_DIALOG_TERM => {
            cont!(services::dialog_term(ctx, st, services::DialogFamily::NpProfile))
        }
        // The PSN friend picker, in the same shape and for the same reasons: no account and
        // no friend list, so it completes with nobody chosen rather than refusing to open.
        sv_nid::NP_FRIEND_LIST_DIALOG_INIT => {
            cont!(services::dialog_init(ctx, st, services::DialogFamily::NpFriendList))
        }
        sv_nid::NP_FRIEND_LIST_DIALOG_GET_STATUS => {
            cont!(services::dialog_get_status(ctx, st, services::DialogFamily::NpFriendList))
        }
        sv_nid::NP_FRIEND_LIST_DIALOG_TERM | sv_nid::NP_FRIEND_LIST_DIALOG_ABORT => {
            cont!(services::dialog_term(ctx, st, services::DialogFamily::NpFriendList))
        }
        // An abort closes its dialog, as IME/Msg aborts do above.
        sv_nid::NET_CHECK_DIALOG_ABORT => cont!(services::dialog_term(ctx, st, services::DialogFamily::NetCheck)),
        sv_nid::NP_SNS_FACEBOOK_DIALOG_ABORT | sv_nid::NP_SNS_FACEBOOK_DIALOG_TERM => {
            cont!(services::dialog_term(ctx, st, services::DialogFamily::NpSnsFacebook))
        }
        sv_nid::NP_TROPHY_SETUP_DIALOG_ABORT => {
            cont!(services::dialog_term(ctx, st, services::DialogFamily::NpTrophySetup))
        }
        // A progress bar on an open message / save-data dialog: nothing is drawn, so moving it
        // succeeds and changes nothing a title can read back.
        sv_nid::MSG_DIALOG_PROGRESS_BAR_INC
        | sv_nid::MSG_DIALOG_PROGRESS_BAR_SET_MSG
        | sv_nid::MSG_DIALOG_PROGRESS_BAR_SET_VALUE
        | sv_nid::SAVEDATA_DIALOG_PROGRESS_BAR_INC
        | sv_nid::SAVEDATA_DIALOG_PROGRESS_BAR_SET_VALUE => cont!(services::dialog_ok(ctx, st)),
        sv_nid::PHOTO_IMPORT_DIALOG_INIT => {
            cont!(services::dialog_init(ctx, st, services::DialogFamily::PhotoImport))
        }
        sv_nid::PHOTO_IMPORT_DIALOG_GET_STATUS => {
            cont!(services::dialog_get_status(ctx, st, services::DialogFamily::PhotoImport))
        }
        sv_nid::PHOTO_IMPORT_DIALOG_TERM => {
            cont!(services::dialog_term(ctx, st, services::DialogFamily::PhotoImport))
        }
        sv_nid::CAMERA_IMPORT_DIALOG_INIT => {
            cont!(services::dialog_init(ctx, st, services::DialogFamily::CameraImport))
        }
        sv_nid::CAMERA_IMPORT_DIALOG_GET_STATUS => {
            cont!(services::dialog_get_status(ctx, st, services::DialogFamily::CameraImport))
        }
        sv_nid::CAMERA_IMPORT_DIALOG_TERM => {
            cont!(services::dialog_term(ctx, st, services::DialogFamily::CameraImport))
        }
        // Their result reads, and the trophy-setup one, all write a zeroed result -
        // which for each of these families is "completed, nothing selected".
        sv_nid::NP_PROFILE_DIALOG_GET_RESULT
        | sv_nid::PHOTO_IMPORT_DIALOG_GET_RESULT
        | sv_nid::CAMERA_IMPORT_DIALOG_GET_RESULT
        | sv_nid::NP_FRIEND_LIST_DIALOG_GET_RESULT => {
            cont!(services::dialog_ok(ctx, st))
        }
        // Aborting a dialog that has already completed, and closing one the title put
        // up itself, both genuinely succeed: there is nothing left running to stop.
        sv_nid::NP_PROFILE_DIALOG_ABORT
        | sv_nid::MSG_DIALOG_CLOSE
        | sv_nid::SAVEDATA_DIALOG_ABORT => cont!(ctx.ret(0)),
        sv_nid::MSG_DIALOG_INIT => cont!(services::dialog_init(ctx, st, services::DialogFamily::Msg)),
        sv_nid::COMMON_DIALOG_IS_RUNNING => cont!(services::common_dialog_is_running(ctx, st)),
        sv_nid::MSG_DIALOG_GET_STATUS => cont!(services::dialog_get_status(ctx, st, services::DialogFamily::Msg)),
        sv_nid::MSG_DIALOG_TERM => cont!(services::dialog_term(ctx, st, services::DialogFamily::Msg)),
        sv_nid::NET_CHECK_DIALOG_INIT => cont!(services::dialog_init(ctx, st, services::DialogFamily::NetCheck)),
        sv_nid::NET_CHECK_DIALOG_GET_STATUS => cont!(services::dialog_get_status(ctx, st, services::DialogFamily::NetCheck)),
        sv_nid::NET_CHECK_DIALOG_TERM => cont!(services::dialog_term(ctx, st, services::DialogFamily::NetCheck)),
        sv_nid::SAVEDATA_DIALOG_INIT => cont!(services::dialog_init(ctx, st, services::DialogFamily::SaveData)),
        sv_nid::SAVEDATA_DIALOG_GET_STATUS | sv_nid::SAVEDATA_DIALOG_GET_SUB_STATUS => {
            cont!(services::dialog_get_status(ctx, st, services::DialogFamily::SaveData))
        }
        sv_nid::SAVEDATA_DIALOG_TERM => cont!(services::dialog_term(ctx, st, services::DialogFamily::SaveData)),
        sv_nid::NP_MESSAGE_DIALOG_INIT => cont!(services::dialog_init(ctx, st, services::DialogFamily::NpMessage)),
        sv_nid::NP_MESSAGE_DIALOG_GET_STATUS => cont!(services::dialog_get_status(ctx, st, services::DialogFamily::NpMessage)),
        sv_nid::NP_MESSAGE_DIALOG_TERM | sv_nid::NP_MESSAGE_DIALOG_ABORT => {
            cont!(services::dialog_term(ctx, st, services::DialogFamily::NpMessage))
        }
        sv_nid::NP_TROPHY_SETUP_DIALOG_INIT => cont!(services::dialog_init(ctx, st, services::DialogFamily::NpTrophySetup)),
        sv_nid::NP_TROPHY_SETUP_DIALOG_GET_STATUS => cont!(services::dialog_get_status(ctx, st, services::DialogFamily::NpTrophySetup)),
        sv_nid::NP_TROPHY_SETUP_DIALOG_TERM => cont!(services::dialog_term(ctx, st, services::DialogFamily::NpTrophySetup)),
        sv_nid::STORE_CHECKOUT_DIALOG_INIT => cont!(services::dialog_init(ctx, st, services::DialogFamily::StoreCheckout)),
        sv_nid::STORE_CHECKOUT_DIALOG_GET_STATUS => cont!(services::dialog_get_status(ctx, st, services::DialogFamily::StoreCheckout)),
        sv_nid::STORE_CHECKOUT_DIALOG_TERM => cont!(services::dialog_term(ctx, st, services::DialogFamily::StoreCheckout)),
        sv_nid::NP_SNS_FACEBOOK_DIALOG_INIT => cont!(services::dialog_init(ctx, st, services::DialogFamily::NpSnsFacebook)),
        sv_nid::NP_SNS_FACEBOOK_DIALOG_GET_STATUS => cont!(services::dialog_get_status(ctx, st, services::DialogFamily::NpSnsFacebook)),
        // The unnamed terms-acceptance family (see `services::DialogFamily::UnnamedTerms`).
        // Its ABORT does not close it: the caller keeps polling for FINISHED after aborting
        // and treats every other status as "poll again", so a close would read as NONE
        // forever. An abort of a dialog that completes on its own has nothing to cut short.
        sv_nid::COMMON_DIALOG_UNNAMED_TERMS_INIT => {
            cont!(services::dialog_init(ctx, st, services::DialogFamily::UnnamedTerms))
        }
        sv_nid::COMMON_DIALOG_UNNAMED_TERMS_GET_STATUS => {
            cont!(services::dialog_get_status(ctx, st, services::DialogFamily::UnnamedTerms))
        }
        sv_nid::COMMON_DIALOG_UNNAMED_TERMS_GET_RESULT => {
            cont!(services::unnamed_terms_dialog_get_result(ctx, st))
        }
        sv_nid::COMMON_DIALOG_UNNAMED_TERMS_TERM => {
            cont!(services::dialog_term(ctx, st, services::DialogFamily::UnnamedTerms))
        }
        sv_nid::COMMON_DIALOG_UNNAMED_TERMS_ABORT => cont!(services::dialog_ok(ctx, st)),
        sv_nid::IME_DIALOG_INIT => cont!(services::dialog_init(ctx, st, services::DialogFamily::Ime)),
        sv_nid::IME_DIALOG_GET_STATUS => cont!(services::dialog_get_status(ctx, st, services::DialogFamily::Ime)),
        sv_nid::IME_DIALOG_TERM => cont!(services::dialog_term(ctx, st, services::DialogFamily::Ime)),
        // An abort closes the dialog: it must stop reporting FINISHED, or a title that
        // aborts and re-polls sees a completion it cancelled.
        sv_nid::IME_DIALOG_ABORT => cont!(services::dialog_term(ctx, st, services::DialogFamily::Ime)),
        sv_nid::MSG_DIALOG_ABORT => cont!(services::dialog_term(ctx, st, services::DialogFamily::Msg)),
        // The text-entry dialog is the one family whose result is not "zeroed reads as
        // OK": it reports the CLOSE button, because off-console nobody typed anything.
        sv_nid::IME_DIALOG_GET_RESULT => cont!(services::ime_dialog_get_result(ctx, st)),
        // Result reads and per-frame pumping succeed with the caller's (zeroed)
        // result struct untouched; the update pump has no system UI to animate.
        sv_nid::MSG_DIALOG_GET_RESULT => cont!(services::msg_dialog_get_result(ctx, st)),
        sv_nid::COMMON_DIALOG_UPDATE
        | sv_nid::NET_CHECK_DIALOG_GET_RESULT
        | sv_nid::SAVEDATA_DIALOG_GET_RESULT
        | sv_nid::SAVEDATA_DIALOG_CONTINUE
        | sv_nid::SAVEDATA_DIALOG_FINISH
        | sv_nid::SAVEDATA_DIALOG_SUB_CLOSE
        | sv_nid::NP_MESSAGE_DIALOG_GET_RESULT
        | sv_nid::STORE_CHECKOUT_DIALOG_GET_RESULT
        | sv_nid::NP_SNS_FACEBOOK_DIALOG_GET_RESULT_LONG_TOKEN => {
            cont!(services::dialog_ok(ctx, st))
        }

        _ => {
            // No handler for this NID. Do NOT fake a success: a silent `ret(0)` lets
            // the guest continue on a false premise and desync into a spin or memory
            // corruption far from here (the exact failure mode this project keeps
            // hitting). Record it for the report and stop the run loudly, naming the
            // call so the fix is "implement this NID", pinpointed. Every legitimate
            // offline no-op has its own explicit arm above returning 0 deliberately;
            // reaching here means the NID is genuinely unhandled.
            st.capture.note_unimplemented(library_nid, func_nid, nid::name(func_nid));
            let name = nid::name(func_nid);
            // Report the CALL, not just its name. For a library with no published
            // prototype the only source for the signature is the title's own use of
            // it, and this is the one moment that evidence exists: r0-r3 as the guest
            // passed them, the first stack words in case the call takes more than four
            // arguments, and a short dump of whatever each pointer-looking argument
            // points at (a work-area size, a struct's leading fields). Cheap - it runs
            // once, on the way to stopping the run.
            let arg_dump = describe_call_args(ctx);
            // ...and WHO called it. `lr` names only the immediate caller, which for a
            // library reached through a table of one-line thunks is always the thunk -
            // the useful frame is the one above it. See [`guest_return_trail`].
            let trail = guest_return_trail(ctx, 96);
            // ...and every OTHER import this title has no handler for. A run stops on the
            // first one it calls, so without this each report names one gap and the next
            // takes another round trip; the linker already knows the whole list.
            let others: Vec<String> = st
                .unhandled_imports()
                .iter()
                .filter(|&&(_, f)| f != func_nid)
                .map(|(l, f)| format!("{l:08x}:{f:08x}"))
                .collect();
            let others = if others.is_empty() {
                String::new()
            } else {
                format!(
                    "\n  the title imports {} other function(s) with no handler (lib:nid), any of which \
                     stops the run the same way if called:\n    {}",
                    others.len(),
                    others.join(" ")
                )
            };
            return SvcOutcome::Fatal(format!(
                "unimplemented NID {name} (lib={library_nid:#010x} nid={func_nid:#010x})                  called by thread {:#x}; implement it (no silent stub)
{arg_dump}                   return trail: {trail}{others}",
                st.current_thread(),
            ));
        }
    };
    // Diagnostic (`RUST_LOG=vitaslop::err=debug`): log any handler that returns an
    // SCE error code (top bit set) - the fastest way to find an HLE call whose
    // failure sends the guest down an unexpected (error/cleanup) path.
    let r = ctx.regs[0];
    if r & 0x8000_0000 != 0 {
        tracing::debug!(
            target: "vitaslop::err",
            thid = st.current_thread(),
            name = nid::name(func_nid),
            nid = format_args!("{func_nid:#010x}"),
            ret = format_args!("{r:#010x}"),
            "error return"
        );
    }
    outcome
}

#[cfg(test)]
mod frame_boundary_tests {
    use super::*;
    use crate::host::VitaState;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use vitaslop_transpiler::abi::REG_COUNT;

    /// Dispatch one NID with the given r0..r3 and report the outcome's kind. The
    /// distinction under test is coarse (does this count a display frame or not), so
    /// the outcome is reduced to a name rather than compared structurally.
    fn outcome_of(nid_lib: u32, nid_fn: u32, args: [u32; 4]) -> &'static str {
        let mut regs = [0u32; REG_COUNT];
        regs[..4].copy_from_slice(&args);
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 4096];
        let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
        // The frame/yield distinction only exists under the preemptive scheduler; the
        // single-worker model has nothing to yield to and returns Continue throughout.
        st.set_preemptive(true);
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = crate::host::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        match dispatch(nid_lib, nid_fn, &mut ctx, &mut st) {
            SvcOutcome::Flip => "Flip",
            SvcOutcome::Reschedule => "Reschedule",
            SvcOutcome::Block => "Block",
            SvcOutcome::Continue => "Continue",
            SvcOutcome::Halt => "Halt",
            SvcOutcome::ThreadExit => "ThreadExit",
            SvcOutcome::CallGuest => "CallGuest",
            SvcOutcome::Fatal(m) => panic!("dispatch refused the call: {m}"),
        }
    }

    /// >>> THE HANDLERS THAT CAN PARK ARE NOT IN THE DERIVED FAST SET.
    ///
    /// The generated table is only as good as the shape test `build.rs` applies to the arms,
    /// and the failure that would matter is silent: a mis-parse that admitted a PARKING
    /// handler makes the browser end the run the first time that call blocks. So every
    /// suspending handler this engine has is named here with the outcome it owes, and
    /// required to be absent. `sceGxmEndScene` is the one the old hand-written list called
    /// out in prose; it is here with the other eighteen, and it is excluded now for a
    /// structural reason rather than a remembered one - its arm returns an `SvcOutcome`.
    #[test]
    fn no_parking_handler_is_fast() {
        let parks: &[(u32, &str)] = &[
            (
                gxm_nid::END_SCENE,
                "a small target's completion parks the thread in the browser",
            ),
            (
                gxm_nid::FINISH,
                "completes the frame's scenes at the guest's own GPU wait",
            ),
            (
                gxm_nid::NOTIFICATION_WAIT,
                "the same completion, on one notification",
            ),
            (
                gxm_nid::DISPLAY_QUEUE_ADD_ENTRY,
                "Flip - the frame ends here",
            ),
            (gxm_nid::WAIT_EVENT, "waits on the GXM event"),
            (
                sv_nid::SHARED_FB_END,
                "Flip - a SceSharedFb title's present",
            ),
            (lw_nid::WAIT_LW_COND, "parks until signalled"),
            (lw_nid::LOCK_LW_MUTEX, "parks behind the owner"),
            (sync_nid::LOCK_MUTEX, "parks behind the owner"),
            (sync_nid::WAIT_SEMA, "parks until signalled"),
            (sync_nid::WAIT_COND, "parks until signalled"),
            (
                sync_nid::WAIT_EVENT_FLAG,
                "parks until the pattern is satisfied",
            ),
            (tm_nid::DELAY_THREAD, "Reschedule - that IS the call"),
            (tm_nid::EXIT_THREAD, "ThreadExit"),
            (lk_nid::EXIT_PROCESS, "Halt"),
            (lk_nid::WAIT_THREAD_END, "parks until the thread ends"),
            (lk_nid::START_THREAD, "hands the CPU to the new thread"),
            (lk_nid::WAIT_SIGNAL, "parks until signalled"),
            (display_nid::WAIT_VBLANK_START, "parks until the vblank"),
            (
                display_nid::WAIT_SET_FRAME_BUF,
                "parks until the flip is taken",
            ),
            (io_nid::IO_READ, "a blocking read"),
            (audio_nid::OUT_OUTPUT, "parks when the port's queue is full"),
            (audioin_nid::INPUT, "parks for the capture period"),
            (fiber_nid::RUN, "switches stacks"),
            (rudp_nid::POLL_WAIT, "parks for its timeout"),
        ];
        for (nid_fn, why) in parks {
            // Against the DERIVED rule, not against `fast_nid`: which SET is in use is a knob,
            // and a test that only asked the knob would go quiet on the day the default flips.
            assert!(
                !fast_admissible(*nid_fn),
                "{} is admitted by the derived rule but {why} - a fast call that suspends ENDS \
                 the run in the browser. Its dispatch arm must return its own SvcOutcome.",
                nid::name(*nid_fn)
            );
            assert!(
                !fast_nid(*nid_fn),
                "{} is in the fast set in use but {why}",
                nid::name(*nid_fn)
            );
            assert!(
                !DISPATCH_CONT_ONLY.contains(nid_fn),
                "{} was read off the dispatch table as a `cont!` arm and it is not one - \
                 build.rs has mis-parsed the match",
                nid::name(*nid_fn)
            );
        }
    }

    /// >>> EVERY NID [`fast_nid`] ROUTES THROUGH THE NON-SUSPENDING TRAP REALLY CANNOT SUSPEND.
    ///
    /// The browser binds that trap to a plain function: a handler that returned anything but
    /// `Continue` there would end the run. So the WHOLE derived set is dispatched here with
    /// zeroed registers over zeroed memory and required to CONTINUE. The arm shape (`cont!`)
    /// is what admits a NID and the shape makes this true by construction - which is the
    /// point: this is that construction checked against the real dispatch, so a generated
    /// table that named the wrong arm shows up here rather than on a device.
    ///
    /// A handler is allowed to PANIC on zeroed arguments (several read a guest struct the
    /// test never builds); that is not what is under test, so it is caught and counted. What
    /// is not allowed is returning an outcome that suspends.
    #[test]
    fn the_fast_nids_only_continue() {
        let mut checked = 0usize;
        let mut panicked = Vec::new();
        for &nid_fn in DISPATCH_CONT_ONLY {
            if !fast_admissible(nid_fn) {
                continue;
            }
            let run = std::panic::catch_unwind(|| outcome_of(0, nid_fn, [0, 0, 0, 0]));
            match run {
                Ok(outcome) => {
                    assert_eq!(
                        outcome,
                        "Continue",
                        "{} is routed through the non-suspending trap but did not CONTINUE",
                        nid::name(nid_fn)
                    );
                    checked += 1;
                }
                Err(_) => panicked.push(nid::name(nid_fn)),
            }
        }
        assert!(
            checked > DISPATCH_CONT_ONLY.len() / 2,
            "only {checked} of {} fast NIDs actually ran - too many panicked on zeroed \
             arguments for this to be evidence of anything ({panicked:?})",
            DISPATCH_CONT_ONLY.len()
        );
    }

    /// >>> THE DERIVED SET IS THE DISPATCH TABLE'S `cont!` ARMS, AND IT COVERS THE OLD LIST.
    ///
    /// Three claims. That the derivation actually ran (a parse that came adrift would leave a
    /// tiny set, and a tiny set is a silent performance regression). That the set has no
    /// duplicate NID, which would mean two arms claim one call. And that every NID the
    /// hand-written list named is still fast - the derived set must be a superset of what it
    /// replaced, or this change is a regression on the title that list came from.
    #[test]
    fn the_curated_list_is_a_subset_of_the_derived_one() {
        assert!(
            DISPATCH_CONT_ONLY_ARMS > 600 && DISPATCH_CONT_ONLY.len() > DISPATCH_CONT_ONLY_ARMS,
            "the derived set is {} NIDs over {DISPATCH_CONT_ONLY_ARMS} arms, which is far \
             short of the dispatch table - build.rs has come adrift from the source",
            DISPATCH_CONT_ONLY.len()
        );
        let mut seen = std::collections::BTreeSet::new();
        for &n in DISPATCH_CONT_ONLY {
            assert!(
                seen.insert(n),
                "{} appears twice in the dispatch table",
                nid::name(n)
            );
        }
        for &n in CURATED_FAST_NIDS {
            assert!(
                seen.contains(&n),
                "{} was on the hand-written fast list but its arm is not `cont!` - the \
                 derived set would drop it, which is a regression on the title that list \
                 came from",
                nid::name(n)
            );
            assert!(
                fast_admissible(n),
                "{} is no longer admitted by the derived rule",
                nid::name(n)
            );
            assert!(
                fast_nid(n),
                "{} is no longer fast at today's default",
                nid::name(n)
            );
            assert!(
                inline_op(n).is_none(),
                "{} has an inline form, so routing it through a trap is unreachable",
                nid::name(n)
            );
        }
        for (n, why) in FAST_EXCLUDED {
            assert!(
                seen.contains(n),
                "{} is on the exclusion list ({why}) but its arm is not `cont!` anyway - an \
                 exclusion that excludes nothing reads as a fact and is not one",
                nid::name(*n)
            );
            assert!(
                !fast_admissible(*n),
                "{} is excluded but still admitted",
                nid::name(*n)
            );
        }
    }

    /// >>> EVERY NID [`stub_inline_op`] INLINES REALLY IS A BARE CONSTANT RETURN.
    ///
    /// The inline form emits `r0 = 0` and never reaches the host, so anything else its
    /// handler did simply stops happening - silently, and only in a build that inlines. This
    /// is the admissibility test written down: dispatch each one with poisoned registers over
    /// poisoned memory and require that it CONTINUES, answers 0, and leaves guest memory
    /// exactly as it found it. A stub that grows a body later fails here, in the same commit
    /// that gives it one, rather than being quietly skipped in the browser.
    #[test]
    fn the_inlined_stubs_are_stubs() {
        for nid_fn in [
            ngs_nid::SYSTEM_SET_FLAGS,
            ngs_nid::VOICE_BYPASS_MODULE,
            ngs_nid::VOICE_GET_PARAMS_OUT_OF_RANGE,
            ngs_nid::SYSTEM_LOCK,
            ngs_nid::SYSTEM_UNLOCK,
        ] {
            assert!(
                super::stub_inline_op(nid_fn).is_some(),
                "{} is in the test's list but not in stub_inline_op's",
                crate::nid::name(nid_fn),
            );
            let (outcome, r0, wrote) = stub_probe(crate::nid::lib::SCE_NGS, nid_fn);
            assert_eq!(
                outcome,
                "Continue",
                "{} suspended",
                crate::nid::name(nid_fn)
            );
            assert_eq!(r0, 0, "{} answered something", crate::nid::name(nid_fn));
            assert!(!wrote, "{} wrote guest memory", crate::nid::name(nid_fn));
        }
        // `sceCtrlSetSamplingMode` is NOT a stub: it records the mode the sticks are sampled in.
        assert!(super::stub_inline_op(ctrl_nid::SET_SAMPLING_MODE).is_none());
        // `sceKernelSetGPO` is the VOID one: it leaves r0 exactly as the guest passed it,
        // which is why it is inlined as a `Nop` rather than as a constant return.
        let (outcome, r0, wrote) = stub_probe(crate::nid::lib::SCE_SYSMEM, sm_nid::SET_GPO);
        assert_eq!((outcome, r0, wrote), ("Continue", 0x40, false));
        assert!(matches!(
            super::stub_inline_op(sm_nid::SET_GPO),
            None | Some(vitaslop_transpiler::InlineOp::Nop)
        ));
    }

    /// Dispatch one NID with POISONED r0..r3 over POISONED memory, and report
    /// `(outcome, r0, whether any guest byte changed)`. The poison is what makes the last
    /// two mean anything: a handler that leaves r0 alone would pass an `r0 == 0` check on a
    /// zeroed register file for the wrong reason.
    fn stub_probe(nid_lib: u32, nid_fn: u32) -> (&'static str, u32, bool) {
        let mut regs = [0xDEAD_BEEFu32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        // A pointer argument has to be IN RANGE, or a handler that writes through it would
        // decline for that reason rather than because it writes nothing.
        regs[..4].copy_from_slice(&[0x40, 0x80, 0xC0, 0x100]);
        let before = vec![0xA5u8; 4096];
        let mut bytes = before.clone();
        let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = crate::host::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        let outcome = match dispatch(nid_lib, nid_fn, &mut ctx, &mut st) {
            SvcOutcome::Continue => "Continue",
            SvcOutcome::Flip => "Flip",
            SvcOutcome::Reschedule => "Reschedule",
            SvcOutcome::Block => "Block",
            SvcOutcome::Halt => "Halt",
            SvcOutcome::ThreadExit => "ThreadExit",
            SvcOutcome::CallGuest => "CallGuest",
            SvcOutcome::Fatal(m) => panic!("dispatch refused the call: {m}"),
        };
        (outcome, regs[0], bytes != before)
    }

    /// A voluntary yield is NOT a display frame. `sceKernelDelayThread(0)` and
    /// `sceDisplayWaitVblankStartMulti(0)` both mean "give someone else the CPU"
    /// and a worker can spin on either thousands of times between two rendered
    /// frames. Counting them as frames inflates the frame clock by an arbitrary,
    /// title-dependent factor, which silently desynchronises every frame-keyed
    /// input script from the game it is driving (a scripted button press lands in a
    /// fraction of a game frame and the guest never samples it) and makes every
    /// per-frame timing figure meaningless. Only `sceGxmDisplayQueueAddEntry` -
    /// the guest handing a finished frame to scanout - ends a frame.
    #[test]
    fn only_a_display_queue_entry_counts_as_a_frame_boundary() {
        // A yield with NOBODY TO YIELD TO returns to the caller - see
        // `VitaState::yield_would_repick_this_thread`. The probe's state has one thread and no
        // pending wake, so this is that case; what the test is about is that it is not a FRAME.
        assert_eq!(
            outcome_of(nid::lib::SCE_THREADMGR, tm_nid::DELAY_THREAD, [0, 0, 0, 0]),
            "Continue",
            "delayThread(0) is a plain yield, not a frame"
        );
        assert_eq!(
            outcome_of(
                nid::lib::SCE_DISPLAY_USER,
                display_nid::WAIT_VBLANK_START_MULTI,
                [0, 0, 0, 0]
            ),
            "Reschedule",
            "waitVblankStartMulti(0) asks for no wait at all, so it is not a frame"
        );
        // A real (nonzero) wait still parks the thread on the virtual clock.
        assert_eq!(
            outcome_of(
                nid::lib::SCE_THREADMGR,
                tm_nid::DELAY_THREAD,
                [1000, 0, 0, 0]
            ),
            "Block",
            "a real delay parks the caller"
        );
        assert_eq!(
            outcome_of(
                nid::lib::SCE_GXM,
                gxm_nid::DISPLAY_QUEUE_ADD_ENTRY,
                [0, 0, 0, 0]
            ),
            "Flip",
            "queueing a finished frame for scanout IS the frame boundary"
        );
    }
}

/// The parallel run's two policies: which inline forms survive it, and which host calls must
/// be forwarded to the worker that owns the emulator's JavaScript.
#[cfg(test)]
mod smp_policy_tests {
    use super::*;
    use crate::nid::{
        audio as au, display as d, gxm as g, iofilemgr as io, lwsync as lw, services as sv,
        videodec as vd,
    };
    use vitaslop_transpiler::{InlineOp as I, LwMutexLayout};

    #[test]
    fn the_calls_that_reach_run_worker_javascript_are_forwarded_and_the_frame_path_is_not() {
        for n in [io::IO_READ, vd::AVCDEC_DECODE, vd::AVCDEC_CREATE_DECODER] {
            assert!(
                smp_owner_only(n),
                "{} must run on the run worker",
                crate::nid::name(n)
            );
        }
        // With a storage view on every guest worker, a file read runs where it is made; the
        // decoder still needs the run worker's WebCodecs.
        assert!(
            !smp_forwarded(io::IO_READ, true),
            "a file read is local when storage is shared"
        );
        assert!(
            smp_forwarded(vd::AVCDEC_DECODE, true),
            "a decode is forwarded whatever storage is"
        );
        // The frame's own traffic runs where it is made: forwarding it would put every draw
        // behind a round trip to the run worker. Audio output writes a shared ring through
        // per-worker views, and a common dialog's status is host state - both are polled
        // every frame, and a forward parks the poller until the present is over.
        for n in [
            g::DRAW,
            g::DRAW_PRECOMPUTED,
            lw::LOCK_LW_MUTEX,
            d::GET_VCOUNT,
            au::OUT_OUTPUT,
            sv::SAVEDATA_DIALOG_GET_STATUS,
            sv::NP_TROPHY_SETUP_DIALOG_GET_STATUS,
            sv::APPUTIL_SYSTEM_PARAM_GET_INT,
        ] {
            assert!(
                !smp_owner_only(n),
                "{} must not be forwarded",
                crate::nid::name(n)
            );
        }
    }

    #[test]
    fn a_parallel_link_keeps_global_mirror_words_and_refuses_per_thread_and_lock_forms() {
        let vcount = I::LoadMirror {
            slot: mirror::SLOT_VCOUNT,
        };
        assert_eq!(smp_inline_filter(0, vcount), Some(vcount));
        let bank = I::LoadMirror {
            slot: mirror::SLOT_SA_BANK,
        };
        assert_eq!(smp_inline_filter(0, bank), Some(bank));
        // The vblank read keeps its value and loses the per-thread spin budget.
        assert_eq!(
            smp_inline_filter(
                0,
                I::LoadMirrorParking {
                    slot: mirror::SLOT_VCOUNT,
                    budget: mirror::SLOT_SPIN_BUDGET
                }
            ),
            Some(vcount)
        );
        // Per-thread slots: one block, several current threads - so each instance carries its
        // own word instead.
        assert_eq!(
            smp_inline_filter(
                0,
                I::LoadMirror {
                    slot: mirror::SLOT_CURRENT_THREAD
                }
            ),
            Some(I::ThreadWord { cur: true })
        );
        assert_eq!(
            smp_inline_filter(
                0,
                I::LoadMirror {
                    slot: mirror::SLOT_THREAD_ID
                }
            ),
            Some(I::ThreadWord { cur: false })
        );
        // Pairs would tear across a refresh on another worker: one atomic 64-bit word instead.
        assert_eq!(
            smp_inline_filter(
                0,
                I::LoadMirrorPair {
                    slot: mirror::SLOT_CLOCK_LO
                }
            ),
            Some(I::LoadClock64 { rtc: false })
        );
        assert_eq!(
            smp_inline_filter(
                0,
                I::StoreMirrorPair {
                    slot: mirror::SLOT_RTC_LO
                }
            ),
            Some(I::StoreClock64 { rtc: true })
        );
        // The elided yield asks about THIS worker's runnable threads.
        assert_eq!(
            smp_inline_filter(
                0,
                I::DelayYield {
                    free_slot: 10,
                    run_slot: 11,
                    cap: 4
                }
            ),
            Some(I::SmpDelayYield { cap: 4 })
        );
        // Check-then-store locks are not atomic across workers: the lightweight mutex becomes
        // its compare-and-swap spelling, the kernel mutex stays on the host.
        let layout = LwMutexLayout {
            id: 0,
            owner: 4,
            count: 8,
            waiters: 12,
        };
        let thread_slot = mirror::SLOT_CURRENT_THREAD;
        assert_eq!(
            smp_inline_filter(
                0,
                I::LwMutexLock {
                    layout,
                    thread_slot
                }
            ),
            Some(I::LwMutexSmp { layout, lock: true })
        );
        assert_eq!(
            smp_inline_filter(
                0,
                I::LwMutexUnlock {
                    layout,
                    thread_slot
                }
            ),
            Some(I::LwMutexSmp {
                layout,
                lock: false
            })
        );
        assert_eq!(
            smp_inline_filter(
                0,
                I::KernelMutexLock {
                    layout,
                    thread_slot,
                    table_slot: 0,
                    entries: 64
                }
            ),
            None
        );
        // Guest-owned reads and bulk ops are what they are on hardware: unchanged.
        assert_eq!(smp_inline_filter(0, I::MemCopy), Some(I::MemCopy));
        // The non-suspending trap is refused for a call that has to be forwarded.
        assert_eq!(smp_inline_filter(io::IO_READ, I::Fast), None);
        assert_eq!(smp_inline_filter(g::DRAW, I::Fast), Some(I::Fast));
    }
}

pub use gxm::report_completed_early;

#[cfg(test)]
mod precomputed_state_tests {
    use super::*;
    use crate::host::VitaState;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use vitaslop_transpiler::abi::REG_COUNT;

    const MEM: usize = 2 << 20;
    const STATE: u32 = 0x1000;
    const COPY: u32 = 0x1100;
    const FOREIGN: u32 = 0x2000;

    fn word(bytes: &[u8], at: u32) -> u32 {
        let a = at as usize;
        u32::from_le_bytes(bytes[a..a + 4].try_into().unwrap())
    }

    fn put(bytes: &mut [u8], at: u32, v: u32) {
        let a = at as usize;
        bytes[a..a + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn init(st: &mut VitaState, bytes: &mut [u8], state: u32) {
        let mut regs = [0u32; REG_COUNT];
        regs[0] = state;
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(bytes);
        let mut ctx = crate::host::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        assert!(matches!(
            dispatch(0, gxm_nid::PRECOMPUTED_FRAGMENT_STATE_INIT, &mut ctx, st),
            SvcOutcome::Continue
        ));
    }

    /// A RECYCLED struct - our magic left in its first word, something else's pointer where the
    /// block pointer was - is a struct this engine never stamped: `Init` gives it a fresh block
    /// and writes nothing through the stale pointer. A tennis title's court load zeroed a
    /// read-only vtable this way, and the run died in a virtual call through it.
    #[test]
    fn init_never_writes_through_a_block_pointer_it_did_not_allocate() {
        let mut bytes = vec![0u8; MEM];
        bytes[FOREIGN as usize..FOREIGN as usize + 512].fill(0xa5);
        put(&mut bytes, STATE, crate::vita::gxmstate::MAGIC_FRAGMENT);
        put(&mut bytes, STATE + 4, FOREIGN);
        let mut st = VitaState::new(0, MEM as u32, Box::new(DeterministicWorld::default()));
        init(&mut st, &mut bytes, STATE);
        assert!(bytes[FOREIGN as usize..FOREIGN as usize + 512].iter().all(|&b| b == 0xa5));
        let block = word(&bytes, STATE + 4);
        assert!(block != 0 && block != FOREIGN, "block {block:#x}");
        assert_eq!(word(&bytes, STATE), crate::vita::gxmstate::MAGIC_FRAGMENT);
    }

    /// Re-initialising a state in place keeps its block (no allocation per `Init`), while a
    /// by-value COPY that is initialised gets its own - `Init` is a new state, and zeroing the
    /// shared block would wipe the original's textures.
    #[test]
    fn reinit_keeps_its_block_and_an_initialised_copy_gets_its_own() {
        let mut bytes = vec![0u8; MEM];
        let mut st = VitaState::new(0, MEM as u32, Box::new(DeterministicWorld::default()));
        init(&mut st, &mut bytes, STATE);
        let block = word(&bytes, STATE + 4);
        init(&mut st, &mut bytes, STATE);
        assert_eq!(word(&bytes, STATE + 4), block, "re-init moved the block");
        let len = crate::vita::gxmstate::off::BYTES as usize;
        bytes.copy_within(STATE as usize..STATE as usize + len, COPY as usize);
        put(&mut bytes, block, 0x1234_5678);
        init(&mut st, &mut bytes, COPY);
        let copy_block = word(&bytes, COPY + 4);
        assert_ne!(copy_block, block, "the copy's Init reused the original's block");
        assert_eq!(word(&bytes, block), 0x1234_5678, "the copy's Init zeroed the original's block");
    }
}

#[cfg(test)]
mod np_identity_tests {
    use super::*;
    use crate::host::VitaState;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use vitaslop_transpiler::abi::REG_COUNT;

    /// The NP manager's identity calls answer a console with no account in the MANAGER's own
    /// "not signed up" code and write nothing - not another library's code, which a title does not
    /// read as signed out (one title's hub then refused every tap on the screen it asks to tap).
    #[test]
    fn manager_identity_calls_answer_not_signed_up_in_their_own_code() {
        for nid in [
            sv_nid::NP_MANAGER_GET_NP_ID,
            sv_nid::NP_MANAGER_GET_ACCOUNT_REGION,
            sv_nid::NP_MANAGER_GET_CONTENT_RATING_FLAG,
            sv_nid::NP_MANAGER_GET_CHAT_RESTRICTION_FLAG,
            sv_nid::NP_MANAGER_GET_CACHED_PARAM,
        ] {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&[0x100, 0x200, 0x300, 0]);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut bytes = vec![0xa5u8; 4096];
            let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
            {
                let mut mem = SliceMemory(&mut bytes);
                let mut ctx = crate::host::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                assert!(matches!(
                    dispatch(0, nid, &mut ctx, &mut st),
                    SvcOutcome::Continue
                ));
            }
            assert_eq!(regs[0], 0x8055_050A, "{}", crate::nid::name(nid));
            assert!(
                bytes.iter().all(|&b| b == 0xa5),
                "{} wrote its output",
                crate::nid::name(nid)
            );
        }
    }

    /// Call one NID through `dispatch` with pointer-looking arguments and return r0, asserting
    /// the call wrote nothing.
    fn call(nid: u32) -> u32 {
        let mut regs = [0u32; REG_COUNT];
        regs[..4].copy_from_slice(&[0x100, 0x200, 0x300, 0x400]);
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0xa5u8; 4096];
        let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
        {
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = crate::host::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                dispatch(0, nid, &mut ctx, &mut st),
                SvcOutcome::Continue
            ));
        }
        assert!(
            bytes.iter().all(|&b| b == 0xa5),
            "{} wrote its output",
            crate::nid::name(nid)
        );
        regs[0]
    }

    /// Every NP library answers a console with no account in ITS OWN block's sign-in code. The
    /// NP-utility "invalid id" these all used to share is no library's sign-in answer; libraries
    /// without a block of their own (auth, message, activity) answer with the manager's, since
    /// the account is what they lack.
    #[test]
    fn each_np_library_answers_signed_out_in_its_own_code() {
        const MANAGER_SIGNOUT: u32 = 0x8055_050A;
        const COMMUNITY_NO_LOGIN: u32 = 0x8055_0705;
        const MATCHING2_NOT_NP_SIGN_IN: u32 = 0x8055_0C34;
        const BASIC_SIGNED_OUT: u32 = 0x8055_1D06;
        let table: &[(u32, u32)] = &[
            (sv_nid::NP_AUTH_CREATE_START_REQUEST, MANAGER_SIGNOUT),
            (sv_nid::NP_AUTH_GET_TICKET, MANAGER_SIGNOUT),
            (sv_nid::NP_AUTH_GET_TICKET_PARAM, MANAGER_SIGNOUT),
            (sv_nid::NP_AUTH_GET_ENTITLEMENT_BY_ID, MANAGER_SIGNOUT),
            (sv_nid::NP_AUTH_GET_ENTITLEMENT_ID_LIST, MANAGER_SIGNOUT),
            (sv_nid::NP_ACTIVITY_POST_STATUS, MANAGER_SIGNOUT),
            (sv_nid::NP_MESSAGE_SYNC_MESSAGE, MANAGER_SIGNOUT),
            (sv_nid::NP_MESSAGE_GET_ATTACHED_DATA, MANAGER_SIGNOUT),
            (
                sv_nid::NP_MESSAGE_SET_ATTACHED_DATA_USED_FLAG,
                MANAGER_SIGNOUT,
            ),
            (sv_nid::NP_BASIC_SEND_IN_GAME_DATA_MESSAGE, BASIC_SIGNED_OUT),
            (sv_nid::NP_TUS_CREATE_REQUEST, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_SCORE_CREATE_TITLE_CTX, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_SCORE_CREATE_REQUEST, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_SCORE_RECORD_SCORE, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_SCORE_RECORD_SCORE_ASYNC, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_SCORE_GET_RANKING_BY_RANGE, COMMUNITY_NO_LOGIN),
            (
                sv_nid::NP_SCORE_GET_RANKING_BY_RANGE_ASYNC,
                COMMUNITY_NO_LOGIN,
            ),
            (sv_nid::NP_SCORE_GET_RANKING_BY_NP_ID, COMMUNITY_NO_LOGIN),
            (
                sv_nid::NP_SCORE_GET_RANKING_BY_NP_ID_ASYNC,
                COMMUNITY_NO_LOGIN,
            ),
            (sv_nid::NP_SCORE_POLL_ASYNC, COMMUNITY_NO_LOGIN),
            (
                sv_nid::NP_MATCHING2_CREATE_CONTEXT,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (sv_nid::NP_MATCHING2_CONTEXT_START, MATCHING2_NOT_NP_SIGN_IN),
            (
                sv_nid::NP_MATCHING2_REGISTER_CONTEXT_CALLBACK,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_REGISTER_ROOM_EVENT_CALLBACK,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_REGISTER_ROOM_MESSAGE_CALLBACK,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_SET_DEFAULT_REQUEST_OPT_PARAM,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_GET_SERVER_LOCAL,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_GET_WORLD_INFO_LIST,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (sv_nid::NP_MATCHING2_SEARCH_ROOM, MATCHING2_NOT_NP_SIGN_IN),
            (
                sv_nid::NP_MATCHING2_CREATE_JOIN_ROOM,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (sv_nid::NP_MATCHING2_JOIN_ROOM, MATCHING2_NOT_NP_SIGN_IN),
            (
                sv_nid::NP_MATCHING2_SEND_ROOM_MESSAGE,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (sv_nid::NP_MATCHING2_LEAVE_ROOM, MATCHING2_NOT_NP_SIGN_IN),
            (sv_nid::NP_MATCHING2_GRANT_ROOM_OWNER, MATCHING2_NOT_NP_SIGN_IN),
            (sv_nid::NP_MATCHING2_KICKOUT_ROOM_MEMBER, MATCHING2_NOT_NP_SIGN_IN),
            (
                sv_nid::NP_MATCHING2_GET_ROOM_DATA_EXTERNAL_LIST,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (sv_nid::NP_MATCHING2_SET_ROOM_DATA_EXTERNAL, MATCHING2_NOT_NP_SIGN_IN),
            (sv_nid::NP_MATCHING2_SET_ROOM_DATA_INTERNAL, MATCHING2_NOT_NP_SIGN_IN),
            (
                sv_nid::NP_MATCHING2_SET_ROOM_MEMBER_DATA_INTERNAL,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_REGISTER_SIGNALING_CALLBACK,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_SIGNALING_GET_CONNECTION_STATUS,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_SIGNALING_GET_CONNECTION_INFO,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (sv_nid::NP_TUS_CREATE_TITLE_CTX, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_TUS_GET_DATA_ASYNC, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_TUS_SET_DATA_ASYNC, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_TUS_POLL_ASYNC, COMMUNITY_NO_LOGIN),
            (crate::nid::np::NP_BASIC_JOIN_GAME_ACK_RESPONSE_SEND, BASIC_SIGNED_OUT),
        ];
        for &(nid, want) in table {
            assert_eq!(call(nid), want, "{}", crate::nid::name(nid));
        }
        // Tearing down what was never created still succeeds (no cleanup loops).
        assert_eq!(call(sv_nid::NP_AUTH_DESTROY_REQUEST), 0);
        assert_eq!(call(sv_nid::NP_TUS_DELETE_REQUEST), 0);
        assert_eq!(call(sv_nid::NP_TUS_ABORT_REQUEST), 0);
        // The party library comes up and down locally; every question about a party is the
        // no-party answer.
        for nid in [
            party_nid::INIT,
            party_nid::REGISTER_HANDLER,
            party_nid::CHECK_CALLBACK,
            party_nid::TERM,
        ] {
            assert_eq!(call(nid), 0, "{}", crate::nid::name(nid));
        }
        for nid in [
            party_nid::GET_STATE,
            party_nid::GET_MEMBERS,
            party_nid::GET_MEMBER_INFO,
            party_nid::GET_MEMBER_VOICE_INFO,
        ] {
            assert_eq!(call(nid), 0x8055_2506, "{}", crate::nid::name(nid));
        }
    }
}

#[cfg(test)]
mod float_abi_tests {
    /// Every `#[hostcall]` handler with an `f32`/`f64` parameter or return, as
    /// `(module, function)`, found by reading the handlers' own source. A textual scan rather
    /// than a list, because the list is the thing under test.
    fn float_handlers() -> Vec<(String, String)> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/vita");
        let mut out = Vec::new();
        for entry in std::fs::read_dir(&dir).expect("read src/vita") {
            let path = entry.expect("dir entry").path();
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let module = path.file_stem().unwrap().to_string_lossy().to_string();
            let src = std::fs::read_to_string(&path).expect("read a handler module");
            let mut rest = src.as_str();
            while let Some(at) = rest.find("#[hostcall]") {
                rest = &rest[at + "#[hostcall]".len()..];
                let Some(fn_at) = rest.find("fn ") else { break };
                let sig_end = rest[fn_at..].find('{').map_or(rest.len(), |e| fn_at + e);
                let sig = &rest[fn_at..sig_end];
                let name: String = sig[3..].chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
                let floats = sig
                    .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                    .any(|w| w == "f32" || w == "f64");
                if floats {
                    out.push((module.clone(), name));
                }
            }
        }
        out.sort();
        out
    }

    /// The NID constant(s) whose dispatch arm in this file calls `module::function(`.
    fn arms_calling(dispatch: &str, module: &str, function: &str) -> Vec<String> {
        let needle = format!("{module}::{function}(");
        let mut out = Vec::new();
        let mut from = 0;
        while let Some(at) = dispatch[from..].find(&needle) {
            let at = from + at;
            from = at + needle.len();
            let head = &dispatch[..at];
            let Some(arrow) = head.rfind("=>") else { continue };
            let pattern = head[..arrow].trim_end();
            let start = pattern.rfind(['\n', '|']).map_or(0, |i| i + 1);
            out.push(pattern[start..].trim().to_string());
        }
        out
    }

    /// A handler that takes or returns a float, missing from [`super::float_abi`], is a
    /// handler a narrow-marshalling frontend (the browser) calls with 0.0 for every float.
    #[test]
    fn every_float_handler_is_listed() {
        let dispatch = include_str!("mod.rs");
        let list_at = dispatch.find("pub fn float_abi(").expect("float_abi is in this file");
        // A Windows checkout carries CRLF, so the function's closing line is found either way.
        let tail = &dispatch[list_at..];
        let end = tail.find("\n}\n").or_else(|| tail.find("\n}\r\n")).expect("its end");
        let list = &tail[..end];
        let handlers = float_handlers();
        assert!(
            handlers.iter().any(|(m, f)| m == "gxm" && f == "set_viewport"),
            "the scan found no float handler at all - it is broken, not passing: {handlers:?}"
        );
        for (module, function) in &handlers {
            let arms = arms_calling(dispatch, module, function);
            assert!(!arms.is_empty(), "{module}::{function} takes or returns a float but no dispatch arm here calls it");
            for arm in arms {
                // As a whole word: `SET_VIEWPORT` must not pass on `SET_VIEWPORT_ENABLE`.
                let listed = list.match_indices(arm.as_str()).any(|(i, _)| {
                    !list[i + arm.len()..].starts_with(|c: char| c.is_alphanumeric() || c == '_')
                });
                assert!(
                    listed,
                    "{module}::{function} takes or returns a float, and its NID {arm} is not in `float_abi` - \
                     a frontend that marshals only the core registers would pass it 0.0"
                );
            }
        }
    }
}
