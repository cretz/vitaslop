//! WASM backend: lower each [`ir::Func`] to one wasm function and assemble the
//! module.
//!
//! # Control flow
//! A function's basic blocks become a **dispatch loop**: a `loop` wrapping a
//! `br_table` on a `$bb` (current-block) local, with each block's code emitted in
//! ascending address order. Straight-line fall-through between adjacent blocks
//! needs no branch (control flows through the block boundary); only real jumps
//! and loop back-edges pay a `br` back to the dispatch. Direct calls are wasm
//! `call`s, returns are wasm `return`s - so the wasm call stack mirrors the guest
//! call stack and stays out of the dispatch machinery. This keeps hot loops
//! entirely in-function (no host round-trips) while handling arbitrary intra-
//! function control flow correctly. A relooper that recovers structured loops/
//! ifs for even better codegen can replace the dispatch loop later without
//! touching lowering.
//!
//! # Memory
//! Guest addresses are rebased: linear offset = guest address - `base` (see
//! [`crate::abi`]). Every load/store subtracts `base` before touching memory.
//!
//! # Flags
//! N,Z,C,V are computed eagerly into their globals by the flag statements, using
//! an i64 widening for an always-correct unsigned carry. Lazy flags (compute a
//! condition only where consumed) are a later optimization; the IR seam
//! ([`ir::Stmt::FlagsAdd`]/[`ir::Stmt::FlagsLogic`]) already isolates the choice.

use std::borrow::Cow;
use std::collections::BTreeMap;

use wasm_encoder::{
    BlockType, ConstExpr, DataSection, ElementSection, Elements, Encode, ExportKind,
    ExportSection, Function, FunctionSection, GlobalSection, GlobalType, ImportSection,
    Instruction as W, MemArg, MemorySection, MemoryType, Module, NameMap, NameSection, RefType,
    Section, TableSection, TableType, TypeSection, ValType,
};

use crate::abi;
use crate::ir::{
    BinOp, Block, ConditionCode, FlagMask, Func, MemSize, ParallelKind, ParallelLanes, ParallelOp, Stmt, Term, Value,
};

#[path = "structured.rs"]
mod structured;
pub(crate) use structured::recursive_functions;

/// Wasmtime's own fuel cost for one operator, from `wasmtime_environ`'s
/// `default_operator_cost`: an operator that generates no machine code costs nothing,
/// and everything else costs one.
///
/// This is transcribed rather than invented. The browser's software fuel exists to give
/// the browser the clock signal wasmtime gives native, so the two are only comparable if
/// they bill the same operators - and the difference is not small. `end` alone is one of
/// the most common operators in this codegen (every predicated guest instruction lowers
/// to an `if`/`end` pair), so billing the zero-cost set inflates the browser's idea of
/// how much work it has done, and its clock with it.
fn operator_cost(i: &W) -> u32 {
    match i {
        // Nop and drop generate no code.
        W::Nop | W::Drop => 0,
        // Control flow may create branches, but is generally cheap and free. Note the
        // absence of `if`, which does pay for its conditional check.
        W::Block(_) | W::Loop(_) | W::Unreachable | W::Return | W::Else | W::End => 0,
        _ => 1,
    }
}

/// Whether wasmtime flushes its buffered fuel BEFORE emitting this operator, from the
/// match in `wasmtime_internal_cranelift`'s `fuel_before_op`.
///
/// This is what makes fuel a count of the operators actually EXECUTED rather than of the
/// operators present: a buffered charge is committed at every point control could leave
/// the current straight line, so the arm of an `if` that is not taken is never billed.
/// Charging a whole guest block up front instead - the obvious cheap design - bills every
/// untaken arm in it, and on this codegen that alone ran the browser's clock several
/// times fast.
fn operator_flushes(i: &W) -> bool {
    matches!(
        i,
        // Leaving this function, or entering another one: the counter has to be
        // committed because it may be read while control is elsewhere.
        W::Unreachable
            | W::Return
            | W::Call(_)
            | W::CallIndirect { .. }
            | W::ReturnCall(_)
            | W::ReturnCallIndirect { .. }
            | W::ReturnCallRef(_)
            | W::Throw(_)
            | W::ThrowRef
            // A loop header, so the code before it is counted once rather than per turn.
            | W::Loop(_)
            // A branch whose edge is not known until runtime.
            | W::If(_)
            | W::Br(_)
            | W::BrIf(_)
            | W::BrTable(..)
            | W::BrOnNull(_)
            | W::BrOnNonNull(_)
            // Leaving a scope: there are several ways out, so this is the only chance.
            | W::End
            | W::Else
    )
    // `Block` is deliberately absent: entering one is unconditional, so it is
    // straight-line code and the exit accounts for it.
}

/// The lowering categories operator cost is attributed to - one per [`Stmt`] variant,
/// with the VFP/NEON families split by whether they touch MEMORY, because a register-only
/// vector op and a vector load have nothing in common in this codegen (the low VFP bank is
/// 32 scalar globals, so a `vldm` is a gather).
///
/// # Why this is a second enum rather than a discriminant on `Stmt`
/// It has to stay stable while `Stmt` grows: this is a MEASUREMENT, and a category that
/// silently splits in two between builds makes two runs incomparable. `of` is exhaustive
/// over `Stmt`, so adding a variant is a compile error here rather than a quiet
/// misattribution.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StmtKind {
    SetReg,
    Store,
    FlagsAdd,
    FlagsLogic,
    Svc,
    Import,
    Rbit,
    MulLong,
    Call,
    CallIndirect,
    Guard,
    Vfp,
    VfpMem,
    Neon,
    NeonMem,
    SetThreadPtr,
    Parallel,
    Sel,
    ShiftRegFlags,
    /// Arming or clearing the exclusive monitor (`LDREX`/`STREX`).
    ExclSet,
    /// An SMP build's atomic exclusive access or `CLREX` (`LoadExcl`/`StoreExcl`/`ClearExcl`).
    Exclusive,
    /// An SMP build's memory barrier.
    Fence,
}

impl StmtKind {
    pub const COUNT: usize = 22;

    pub const ALL: [StmtKind; Self::COUNT] = [
        StmtKind::SetReg,
        StmtKind::Store,
        StmtKind::FlagsAdd,
        StmtKind::FlagsLogic,
        StmtKind::Svc,
        StmtKind::Import,
        StmtKind::Rbit,
        StmtKind::MulLong,
        StmtKind::Call,
        StmtKind::CallIndirect,
        StmtKind::Guard,
        StmtKind::Vfp,
        StmtKind::VfpMem,
        StmtKind::Neon,
        StmtKind::NeonMem,
        StmtKind::SetThreadPtr,
        StmtKind::Parallel,
        StmtKind::Sel,
        StmtKind::ShiftRegFlags,
        StmtKind::ExclSet,
        StmtKind::Exclusive,
        StmtKind::Fence,
    ];

    /// Exhaustive over [`Stmt`] on purpose - a new variant must be given a category here
    /// rather than falling into a catch-all that would quietly distort every ranking.
    fn of(stmt: &Stmt) -> StmtKind {
        match stmt {
            Stmt::SetReg(..) => StmtKind::SetReg,
            Stmt::Store { .. } => StmtKind::Store,
            Stmt::FlagsAdd { .. } => StmtKind::FlagsAdd,
            Stmt::FlagsLogic { .. } => StmtKind::FlagsLogic,
            Stmt::ExclSet(..) => StmtKind::ExclSet,
            Stmt::LoadExcl { .. } | Stmt::StoreExcl { .. } | Stmt::ClearExcl => StmtKind::Exclusive,
            Stmt::Fence => StmtKind::Fence,
            Stmt::Svc(..) => StmtKind::Svc,
            Stmt::Import(..) => StmtKind::Import,
            Stmt::Rbit { .. } => StmtKind::Rbit,
            Stmt::MulLong { .. } | Stmt::MulHigh { .. } => StmtKind::MulLong,
            Stmt::Call { .. } => StmtKind::Call,
            Stmt::CallIndirect { .. } => StmtKind::CallIndirect,
            Stmt::Guard(..) => StmtKind::Guard,
            Stmt::Vfp(..) => StmtKind::Vfp,
            Stmt::VfpMem { .. } => StmtKind::VfpMem,
            // The one NEON form that touches memory is split out: on the low bank a
            // vector load is a GATHER across 32 scalar globals, which has nothing in
            // common with a register-to-register lane op.
            Stmt::Neon(crate::ir::NeonStmt::ElemMem { .. }) => StmtKind::NeonMem,
            Stmt::Neon(..) => StmtKind::Neon,
            Stmt::SetThreadPtr(..) => StmtKind::SetThreadPtr,
            Stmt::Parallel { .. } => StmtKind::Parallel,
            Stmt::Sel { .. } => StmtKind::Sel,
            Stmt::ShiftRegFlags { .. } | Stmt::Shifter { .. } => StmtKind::ShiftRegFlags,
            Stmt::SetRet(..) => StmtKind::SetReg,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            StmtKind::SetReg => "set-reg",
            StmtKind::Store => "store",
            StmtKind::FlagsAdd => "flags-add",
            StmtKind::FlagsLogic => "flags-logic",
            StmtKind::Svc => "svc",
            StmtKind::Import => "import",
            StmtKind::Rbit => "rbit",
            StmtKind::MulLong => "mul-long",
            StmtKind::Call => "call",
            StmtKind::CallIndirect => "call-indirect",
            StmtKind::Guard => "guard (predication)",
            StmtKind::Vfp => "vfp",
            StmtKind::VfpMem => "vfp load/store",
            StmtKind::Neon => "neon",
            StmtKind::NeonMem => "neon load/store",
            StmtKind::SetThreadPtr => "set-thread-ptr",
            StmtKind::Parallel => "parallel add/sub",
            StmtKind::Sel => "sel",
            StmtKind::ShiftRegFlags => "shift-reg-flags",
            StmtKind::ExclSet => "excl-set",
            StmtKind::Exclusive => "exclusive (smp)",
            StmtKind::Fence => "fence (smp)",
        }
    }
}

/// A function body under construction: the encoded instruction bytes, and - when the
/// build opted into software fuel - wasmtime's fuel accounting emitted inline as they go.
///
/// # Why the accounting lives here
/// Every instruction in a body passes through [`Body::instruction`], which is the only
/// place that can see both an operator and its position. Wasmtime does its accounting at
/// exactly this seam (`fuel_before_op`, called per operator as it lowers), so mirroring
/// it here mirrors it exactly, rather than approximating it from the IR - and no caller
/// has to remember to charge anything.
///
/// Fuel bookkeeping itself emits through [`Body::untolled`] and is never billed: native
/// meters a module that has none of it, so billing our own instrumentation would charge
/// the browser for work native never does.
///
/// Encoding into a plain `Vec<u8>` rather than straight into a `wasm_encoder::Function`
/// costs nothing and keeps the locals declaration - which depends on choices made after
/// the body is under way - out of the picture until [`Body::into_function`].
struct Body {
    bytes: Vec<u8>,
    /// Whether to emit fuel accounting at all. Captured once at construction so a native
    /// build pays a single branch per instruction and emits byte-identical code.
    fuelled: bool,
    /// Fuel charged but not yet committed to the counter - wasmtime's `fuel_consumed`.
    pending: u32,
    /// Guest ARM instructions retired but not yet committed. Rides the SAME commit as
    /// `pending` (see [`Body::flush`]), which is why the clock costs nothing.
    pending_arm: u32,
    /// Every operator this body has emitted, by the same cost rule, whether or not this
    /// build meters fuel. Counted unconditionally because it is a property of the CODE,
    /// and a native build that never meters is exactly the build whose expansion factor
    /// the calibration needs (see [`Expansion`]).
    billed: u64,
    /// Of `billed`, the moves of ARM core state (registers and flags) to and from the
    /// instance's globals. See [`Expansion::core_state_ops`].
    core_state: u64,
    /// Operators emitted but NOT billed to the work counter - the counter's own commits,
    /// the fuel check, and the register cache's loads and write-backs. A real engine bills
    /// them; we do not, on purpose (they are not guest work). See
    /// [`Expansion::unbilled_ops`], which is what makes that difference predictable rather
    /// than a mystery in a run's numbers.
    unbilled: u64,
    /// The `unbilled` total SPLIT BY WHAT SPENT IT, because "22% of the module is
    /// bookkeeping" names no fix on its own - three unrelated mechanisms share that
    /// bucket and they have three different ceilings.
    ///
    /// `unbilled_work` is the work counter: every [`Body::flush`] commit plus every
    /// [`emit_fuel_check`]. `unbilled_dirty` is the guest-store dirty map. Whatever is
    /// left is the promotion cache's loads and write-backs, which is zero on a build that
    /// does not promote. `flushes` counts the commits themselves, so the commits per
    /// GUEST INSTRUCTION - the number that says whether the flush POLICY is the problem
    /// rather than the commit's size - is readable.
    unbilled_work: u64,
    unbilled_dirty: u64,
    flushes: u64,
    /// Dirty-map marks actually EMITTED, and marks a preceding mark in the same
    /// straight-line run already covers ([`plan_dirty_run`]). The second number is what
    /// the run-mark change is worth, and it has to be counted rather than inferred: the
    /// operator total moves for half a dozen reasons and none of them name this one.
    dirty_marks: u64,
    dirty_marks_elided: u64,
    /// Store sites whose base register is SP (r13). Counted in both arms of the run
    /// coalescer so the census can price the SP-skip idea - dropping the mark outright on
    /// a stack-relative store - without building it. See [`Expansion::dirty_sp_stores`].
    dirty_sp_stores: u64,
    /// Whether the statement now being emitted is one [`plan_dirty_run`] says needs no
    /// mark. Set by the statement loops immediately before each [`emit_stmt`] and read by
    /// [`emit_dirty_mark`]. A field rather than a parameter because the mark is emitted
    /// from five different lowerings, all of them several frames below the loop.
    dirty_covered: bool,
    /// Whether the call statement now being emitted is the block's last and the block then
    /// returns, so it is emitted as a tail call - see [`tail_calls`]. Set by the statement
    /// loop for exactly that statement, the way [`Body::dirty_covered`] is.
    tail_next: bool,
    /// The constant the statement just emitted wrote to `lr`, if that is what it did: the
    /// return address of the direct call that follows (see [`emit_return_check`]).
    lr_set: Option<u32>,
    /// Operators charged to each [`StmtKind`], and how many statements of that kind were
    /// emitted. This is the answer to "which guest lowering is expensive", which no total
    /// can give: a 9.88 average over a corpus containing both `mov r0, r1` and a
    /// 64-bit multiply says nothing about either.
    stmt_ops: [u64; StmtKind::COUNT],
    stmt_count: [u64; StmtKind::COUNT],
    /// Scratch for the nesting in [`emit_stmt`]: what the statement currently being
    /// emitted has spent on its CHILDREN, so its own charge excludes them.
    stmt_child_ops: u64,
    /// [`Stmt::FlagsAdd`] sites bucketed by their live-flag MASK, and how many of them
    /// carry a compile-time-constant carry-in. `flags-add` is the largest single line in
    /// this codegen and it is already gated on liveness, so the only question left is
    /// which shape actually dominates - and an average over sixteen masks answers it
    /// wrongly whichever way it comes out.
    flags_add_live: [u64; 16],
    flags_add_const_cin: u64,
    /// Emitted control-flow shape - see [`Expansion::dispatch_reentries`].
    blocks: u64,
    fallthrough_blocks: u64,
    dispatch_reentries: u64,
    /// Multi-block functions emitted structured, and those that kept the dispatch loop.
    structured_funcs: u64,
    dispatch_funcs: u64,
    /// What holding those moves in wasm LOCALS instead would cost and save, modelled
    /// over this same stream as it is emitted. See [`crate::promote`].
    promotion: crate::promote::RunTracker,
    /// The register file held in wasm LOCALS, when this build promotes it. `None` is the
    /// build that keeps every register on its global - see [`crate::promote`].
    cache: Option<crate::promote::Cache>,
    /// The low-bank NEON cache: what each of Q0..Q7's `L_NQ0 + k` locals holds right now.
    /// See [`NqState`].
    nq: [NqState; NQ_COUNT as usize],
    /// Whether the statement being emitted may use that cache. [`emit_block`] turns it on
    /// for the statement kinds that reach low-bank state only through the cache-aware
    /// accessors, and off (after a write-back) for everything else.
    nq_enabled: bool,
    /// Whether this build uses the cache at all ([`neon_cache`]), read once per body.
    nq_allowed: bool,
    /// The current run's plan ([`plan_neon_run`]): which quads the cache may take.
    nq_allow: [bool; NQ_COUNT as usize],
    /// Which HALVES of each held quad are behind their globals: bit 0 the low double
    /// (lanes 0-1), bit 1 the high (lanes 2-3). A double write dirties one half, a quad
    /// write both, and the write-back sends only the dirty halves - six operators for a
    /// lone double instead of twelve for the quad.
    nq_dirty: [u8; NQ_COUNT as usize],
    /// The cache's own tally, for the expansion report: quads gathered from their globals,
    /// quads written back, and operand accesses served from a local.
    nq_gathers: u64,
    nq_writebacks: u64,
    nq_hits: u64,
}

/// What a low-bank NEON cache local ([`L_NQ0`]) holds.
///
/// # Why a cache, and why it is scoped the way it is
/// The low VFP/NEON bank (S0..S31 = D0..D15 = Q0..Q7) is thirty-two scalar `i32` globals,
/// because the host marshals VFP arguments through them and the JS API cannot read a
/// `v128` global (see the model in `abi`). Every NEON operand on that bank was therefore
/// assembled from four `global.get`s and every result scattered back through four
/// `global.set`s - about 8 operators in and 9 out, against ONE for an upper-bank quad.
///
/// MEASURED (V8 worker profile, a retail racer's race, 33,115 samples): the largest guest
/// function of the whole thread, 4.1% of it SELF, was a 135-instruction straight-line NEON
/// kernel (a hull/ray test) working almost entirely in Q0..Q3 and D0..D7; the next NEON
/// function down had the same shape. That is hand-written NEON, and hand-written NEON uses
/// the argument and callee-saved quads - the "rare in auto-vectorized output" the model was
/// written against does not describe a physics engine.
///
/// So within a block, across a run of statements that touch low-bank state only through
/// the cache-aware accessors ([`neon_get`], [`neon_set`], [`get_d_bits`], [`set_d_bits`]),
/// each quad is gathered ONCE into its local on first use and written back ONCE at the
/// end of the run - or never, if the run only read it. The run ends at any statement that
/// can reach the `s` globals another way (a scalar VFP op, a single-register load/store),
/// at anything that can leave the function or reach the host (a call, an import, a
/// terminator), and at a predicated guard (whose two arms would otherwise disagree about
/// what is cached). Core-register statements do not touch VFP state at all, so a run
/// survives them.
///
/// What this does NOT change: the globals are the architectural state at every point a
/// host, a scheduler or another guest function can observe it - the write-back happens
/// before any of those. A trap INSIDE a run (an out-of-range vector load) prints a
/// register dump from globals that may be behind by that run's writes; the run is not
/// resumed after a trap, so nothing computes on the stale values.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NqState {
    /// The local holds nothing; the globals are current.
    Absent,
    /// The local holds the quad and matches the globals.
    Clean,
    /// The local holds the quad and the globals are BEHIND it - a write-back is owed.
    Dirty,
}

/// `VITASLOP_DIRTY_SP_MARKS=1`: mark SP-relative stores like any other - the arm back from
/// leaving them to the host's stack stamping (see `plan_dirty_run`). Off by default.
fn dirty_sp_marks() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| matches!(emit_var("VITASLOP_DIRTY_SP_MARKS").as_deref(), Ok("1")))
}

impl Body {
    /// A body that emits the register file straight to its globals, and MODELS what
    /// promoting it into locals would cost and save (see [`crate::promote`]).
    fn new() -> Self {
        Self::with_promotion(None)
    }

    /// A body that applies a promotion `plan` - the per-run promoted sets a previous
    /// modelling pass over this same function produced.
    fn with_promotion(cache: Option<crate::promote::Cache>) -> Self {
        let fuelled = fuel_interval() != 0;
        Body {
            bytes: Vec::new(),
            fuelled,
            // Wasmtime starts a function at one, so that even an empty one costs
            // something. Entering a function is real work: it is a call.
            pending: u32::from(fuelled),
            pending_arm: 0,
            billed: 1,
            core_state: 0,
            unbilled: 0,
            unbilled_work: 0,
            unbilled_dirty: 0,
            flushes: 0,
            dirty_marks: 0,
            dirty_marks_elided: 0,
            dirty_sp_stores: 0,
            dirty_covered: false,
            tail_next: false,
            lr_set: None,
            stmt_ops: [0; StmtKind::COUNT],
            stmt_count: [0; StmtKind::COUNT],
            stmt_child_ops: 0,
            flags_add_live: [0; 16],
            flags_add_const_cin: 0,
            blocks: 0,
            fallthrough_blocks: 0,
            dispatch_reentries: 0,
            structured_funcs: 0,
            dispatch_funcs: 0,
            promotion: crate::promote::RunTracker::default(),
            cache,
            nq: [NqState::Absent; NQ_COUNT as usize],
            nq_enabled: false,
            nq_allowed: neon_cache(),
            nq_allow: [false; NQ_COUNT as usize],
            nq_dirty: [0; NQ_COUNT as usize],
            nq_gathers: 0,
            nq_writebacks: 0,
            nq_hits: 0,
        }
    }

    /// Note one operator for the register-promotion model, whether or not it is billed.
    ///
    /// This runs on BOTH emission paths. The `untolled` path is not optional here the way
    /// it is for fuel: [`emit_fuel_check`] emits the scheduler's suspend call through it,
    /// and that call is the single most important sync point in the module - the host
    /// reads the whole register file across it. A model (or a policy) that watched only
    /// the billed path would have missed it.
    fn note_promotion(&mut self, i: &W) {
        if let W::GlobalGet(g) | W::GlobalSet(g) = i
            && crate::promote::is_core(*g) {
                self.promotion.access(*g, matches!(i, W::GlobalSet(_)));
                return;
            }
        if let Some(by) = crate::promote::ends_run(i) {
            self.promotion.sync(by);
        }
    }

    /// Emit one instruction of translated guest work, billing it as wasmtime would.
    fn instruction(&mut self, i: &W) -> &mut Self {
        if self.through_cache(i, true) {
            return self;
        }
        self.raw(i, true)
    }

    /// Emit one instruction of fuel bookkeeping, which is not guest work and is neither
    /// billed nor a flush point.
    ///
    /// It still goes through the promotion cache: the fuel check's host call is emitted
    /// here and it is a SYNC POINT - the scheduler suspends the thread across it and the
    /// host reads the whole register file.
    fn untolled(&mut self, i: &W) -> &mut Self {
        if self.through_cache(i, false) {
            return self;
        }
        self.raw(i, false)
    }

    /// Offer `i` to the register cache. Returns true if the cache emitted a replacement
    /// for it, in which case the caller must not emit `i` itself.
    ///
    /// When there is no cache this only feeds the MODEL, which is what an unpromoted
    /// build reports. The two are mutually exclusive on purpose: the model describes the
    /// unpromoted stream, so running it over a stream the cache has already rewritten
    /// would describe neither build.
    fn through_cache(&mut self, i: &W, billed: bool) -> bool {
        let Some(mut cache) = self.cache.take() else {
            self.note_promotion(i);
            return false;
        };
        // The cache emits through `self`, so it is moved out for the call and put back
        // after: its own emissions must not recurse into it (a write-back is literally a
        // `global.set` of a promoted register).
        let handled = cache.offer(self, i, billed);
        self.cache = Some(cache);
        handled
    }

    /// Encode one instruction WITHOUT offering it to the register cache: the cache's own
    /// loads and write-backs, which move exactly the state it is caching.
    fn raw(&mut self, i: &W, billed: bool) -> &mut Self {
        // >>> EVERY LOAD AND STORE IS SHIFTED BY THE HOST OFFSET HERE, AND NOWHERE ELSE.
        // When the guest region lives inside the host's own linear memory (see
        // `Program::host_off`) every linear address the emitter computes - a rebased guest
        // pointer, the dirty map, the mirror block, the dispatch table - is `host_off` bytes
        // further along. The immediate offset of a memory access is the free place to put
        // that: it costs no operator, and this is the one function every emitted
        // instruction passes through, so no site can be missed. Bulk operations take their
        // addresses from the stack and are shifted at their (few) sites with `emit_host_off`.
        let shifted;
        let i = match shift_by_host_off(i) {
            Some(s) => {
                shifted = s;
                &shifted
            }
            None => i,
        };
        if billed {
            let cost = operator_cost(i);
            self.billed += u64::from(cost);
            // The 16 registers and the 4 flags occupy the first globals, in that order
            // (see `abi`), so one range test identifies a core-state move.
            if let W::GlobalGet(g) | W::GlobalSet(g) = i
                && crate::promote::is_core(*g) {
                    self.core_state += 1;
                }
            if self.fuelled {
                self.pending += cost;
                if operator_flushes(i) {
                    self.flush();
                }
            }
        } else {
            self.unbilled += u64::from(operator_cost(i));
        }
        i.encode(&mut self.bytes);
        self
    }

    /// Commit the buffered charge to the work counter. A no-op when nothing is buffered,
    /// which is common - a flush point immediately after another one buffers nothing, and
    /// emitting a `+= 0` for it would be pure code size on the hottest path there is.
    ///
    /// # One `i64.add` commits BOTH counters
    /// [`abi::WORK_GLOBAL`] packs guest instructions in its high half and operators in its
    /// low half, both counting UP, so one add of a packed constant advances both with no
    /// borrow between them. That is what makes billing the clock in guest instructions
    /// FREE: it is the same four operators the operator-only commit already cost.
    fn flush(&mut self) {
        if !self.fuelled || (self.pending == 0 && self.pending_arm == 0) {
            return;
        }
        let packed = abi::pack_work(self.pending_arm, self.pending);
        self.pending = 0;
        self.pending_arm = 0;
        let mark = self.unbilled_mark();
        self.untolled(&W::GlobalGet(abi::WORK_GLOBAL));
        self.untolled(&W::I64Const(packed));
        self.untolled(&W::I64Add);
        self.untolled(&W::GlobalSet(abi::WORK_GLOBAL));
        self.flushes += 1;
        self.charge_unbilled_work(mark);
    }

    /// The unbilled total as it stands, to be handed back to one of the `charge_unbilled_*`
    /// calls once a span of bookkeeping has been emitted. A MARK rather than a category
    /// flag on `Body` because the spans nest ([`emit_fuel_check`] opens with a
    /// [`flush`](Self::flush)) and a flag would attribute the inner span twice.
    fn unbilled_mark(&self) -> u64 {
        self.unbilled
    }

    /// Attribute everything unbilled since `mark` to the WORK COUNTER.
    fn charge_unbilled_work(&mut self, mark: u64) {
        self.unbilled_work += self.unbilled - mark;
    }

    /// Attribute everything unbilled since `mark` to the guest-store DIRTY MAP.
    fn charge_unbilled_dirty(&mut self, mark: u64) {
        self.unbilled_dirty += self.unbilled - mark;
    }

    /// Buffer a basic block's GUEST INSTRUCTION count, committed by the next [`flush`]
    /// alongside the operator charge. Costs nothing on its own - see [`flush`].
    fn charge_guest_instructions(&mut self, n: u32) {
        if self.fuelled {
            self.pending_arm += n;
        }
    }

    fn into_function<L>(self, locals: L) -> Function
    where
        L: IntoIterator<Item = (u32, ValType)>,
        L::IntoIter: ExactSizeIterator,
    {
        debug_assert_eq!(
            self.pending, 0,
            "a finished body must have committed its fuel; every body ends in `end`, \
             which is a flush point"
        );
        let mut f = Function::new(locals);
        f.raw(self.bytes);
        f
    }
}

impl crate::promote::Sink for Body {
    fn raw(&mut self, i: &W, billed: bool) {
        Body::raw(self, i, billed);
    }
}

/// `VITASLOP_ARM_AT_FRAME=<n>` - hold every trapping diagnostic DISARMED until the
/// run reaches display frame `n`.
///
/// Almost every diagnostic here fires on its FIRST hit, and the first hit of
/// anything interesting is during boot - which makes them useless for a question
/// about frame 2000 of a live game. Arming them by frame fixes that generally, in
/// one place, instead of each knob growing its own "skip the first N" counter (and
/// instead of bisecting such a counter by hand, which is a long, dull dead end).
///
/// The gate is a single 4-byte word in LINEAR MEMORY rather than a wasm global,
/// because the scheduler runs each guest thread as its own instance: a global is
/// per-instance, so arming it would mean reaching into every live thread's store,
/// while linear memory is shared by all of them and the host can write it at any
/// moment. The word sits on its own page above the dispatch table (see
/// [`emit_module`]), so it can never collide with guest memory.
///
/// Zero cost when unset: no gate is emitted at all and the module is byte-identical.
pub fn arm_at_frame() -> Option<u64> {
    use std::sync::OnceLock;
    static CELL: OnceLock<Option<u64>> = OnceLock::new();
    *CELL.get_or_init(|| {
        emit_var("VITASLOP_ARM_AT_FRAME").ok().and_then(|s| s.trim().parse().ok())
    })
}

thread_local! {
    /// Linear-memory byte offset of the "diagnostics armed" word for the module
    /// being emitted on this thread, or 0 when this build has no frame gate. A
    /// thread-local (not a global) because emission is single-threaded per module
    /// while a test binary may emit several modules at once.
    static ARM_WORD_OFF: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Linear-memory byte offset of the store-watchpoint MATCH COUNTER, or 0 when this
    /// build has no watchpoint. Shares the armed word's page, one word above it.
    ///
    /// # Why it is in MEMORY and not a wasm global, which is where it started
    /// The counter has to be shared by every guest thread, and this engine gives each
    /// thread its OWN INSTANCE - so a wasm global is per-THREAD, while the imported
    /// linear memory is the one thing all instances share. With the counter in a global,
    /// `VITASLOP_WATCH_STORE_SKIP` counted separately per thread and a skip that spans
    /// threads could never fire: measured on a container bug whose four writes were three
    /// from one thread and one from another, where `SKIP=3` never trapped at all because
    /// the fourth write was hit number ONE in its own instance. That silence reads as
    /// "the store never happened", which is usually the very thing being tested.
    ///
    /// The read-modify-write is deliberately NOT atomic: this scheduler runs one guest
    /// thread at a time on a single baton, so there is no concurrent access to lose.
    static WATCH_COUNT_OFF: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Emit the store-watchpoint match counter's increment-and-test: bump the shared counter
/// and trap once it passes `VITASLOP_WATCH_STORE_SKIP`. Leaves the stack as it found it.
fn count_and_trap_past_skip(f: &mut Body) {
    let off = WATCH_COUNT_OFF.with(|c| c.get());
    // A build with no counter page keeps the old per-instance global, which is correct
    // whenever the watched address is only ever written by one thread.
    if off == 0 {
        f.instruction(&W::GlobalGet(WATCH_STORE_COUNT_GLOBAL));
        f.instruction(&W::I32Const(1));
        f.instruction(&W::I32Add);
        f.instruction(&W::GlobalSet(WATCH_STORE_COUNT_GLOBAL));
        f.instruction(&W::GlobalGet(WATCH_STORE_COUNT_GLOBAL));
    } else {
        let arg = MemArg { offset: off, align: 2, memory_index: 0 };
        f.instruction(&W::I32Const(0)); // address operand for the store below
        f.instruction(&W::I32Const(0));
        f.instruction(&W::I32Load(arg));
        f.instruction(&W::I32Const(1));
        f.instruction(&W::I32Add);
        f.instruction(&W::LocalTee(L_T2));
        f.instruction(&W::I32Store(arg));
        f.instruction(&W::LocalGet(L_T2));
    }
    f.instruction(&W::I32Const(watch_store_skip() as i32));
    f.instruction(&W::I32GtU);
    f.instruction(&W::If(BlockType::Empty));
    f.instruction(&W::Unreachable);
    f.instruction(&W::End);
}

/// AND the "diagnostics are armed" condition into the value already on the stack.
/// A no-op when this build has no frame gate, so an ungated diagnostic keeps its
/// exact previous shape.
fn and_armed(f: &mut Body) {
    let off = ARM_WORD_OFF.with(|c| c.get());
    if off == 0 {
        return;
    }
    f.instruction(&W::I32Const(0));
    f.instruction(&W::I32Load(MemArg { offset: off, align: 2, memory_index: 0 }));
    f.instruction(&W::I32And);
}

// --- guest-store dirty map ------------------------------------------------
//
// One byte per 4 KB page of linear memory, set to 1 by every translated store. The
// runtime reads it to answer "can this region of guest memory have changed since I
// last looked?" exactly, without reading the region.
//
// # Why it exists
// A texture lives in guest memory and the capture needs its PIXELS, so it retains a
// snapshot and compares it against guest memory once per scene to find out whether it
// is still current (see `TextureSnapshots`). That compare is EXACT and it is
// enormous: measured on a live race, 116.8 MB a frame, 40% of the whole frame, and it
// re-reads 0.0 MB - it is paying memory bandwidth to prove nothing changed.
//
// The Vita does none of this: GXM hands the GPU a pointer and the SGX reads texture
// memory through the MMU when it rasterises. The compare is an artefact of decoupling
// capture from render, and the exact way to remove it is to know which pages the guest
// wrote - which the guest itself can say, for the cost of a few instructions per store.
//
// # It is ON EVERYWHERE, and the reason it once was not is stale
// The old argument was that the mark is real wasm instructions, that native wasmtime
// bills every operator it executes, and that the game clock - then priced in fuel -
// would therefore speed up with the map on. **The clock is no longer priced in fuel.**
// It is billed in retired ARM instructions, so the marks cannot reach it, and that is
// not an argument any more - it is a MEASUREMENT: 2026-08-20a ran a retail race to
// frame 10,000 with the map on and off and the two arms are identical at frame 9,600 to
// the digit (`guest clock 162.179s`, `11 scenes / 829 draws`, the same per-target draw
// breakdown). The guest timeline does not move, so no scripted run re-times.
//
// What the map is worth on native, same pair of runs, over a 400-frame shot window:
// **median rendered frame 37.54 -> 23.83 ms (-36.5%)**, and index expansion **4,220.7
// misses / 511.0 hits per frame -> 151.3 / 4,580.4**. Without the map every index
// buffer is re-snapshotted into a fresh `Arc` every frame and nothing downstream can
// hold one, which is how the desktop came to report "indices never become resident" for
// a defect the BROWSER - which has always had the map - never had.
//
// So it is on by default and `VITASLOP_DIRTY_PAGES=0` is the arm that turns it OFF.
// That knob is VALUE-sensitive on purpose: an A/B arm spelled `=0` that reads as ON is a
// trap this project has already paid for once.
thread_local! {
    /// Whether modules emitted on this thread mark their stores. `u8::MAX` is the
    /// "never set" sentinel, so a host can ask for OFF explicitly and mean it.
    static DIRTY_TRACKING: std::cell::Cell<u8> = const { std::cell::Cell::new(u8::MAX) };
    /// Linear-memory byte offset of the dirty map for the module being emitted on this
    /// thread, or 0 when this build has none. Thread-local for the same reason as
    /// [`ARM_WORD_OFF`].
    static DIRTY_OFF: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Where linear offset 0 of the guest layout sits in the memory the module actually
    /// runs in - see [`crate::Program::host_off`]. Set by `emit_module` for the module
    /// being emitted on this thread; 0 for a self-contained module.
    static HOST_OFF: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The host offset in force for the module being emitted on this thread.
fn host_off() -> u64 {
    HOST_OFF.with(|c| c.get())
}

/// `i` with its memory immediate moved along by the host offset, or `None` when `i` is not
/// a memory access (or there is no offset) and is to be emitted as it is. Covers every
/// load/store form this emitter produces; a form added later that is not listed here
/// would read the wrong bytes under a host offset, which the `host_off_shifts_every_form`
/// test is there to catch.
fn shift_by_host_off(i: &W) -> Option<W<'static>> {
    let h = host_off();
    if h == 0 {
        return None;
    }
    let s = |m: &MemArg| MemArg { offset: m.offset + h, align: m.align, memory_index: m.memory_index };
    Some(match i {
        W::I32Load(m) => W::I32Load(s(m)),
        W::I64Load(m) => W::I64Load(s(m)),
        W::F32Load(m) => W::F32Load(s(m)),
        W::F64Load(m) => W::F64Load(s(m)),
        W::I32Load8S(m) => W::I32Load8S(s(m)),
        W::I32Load8U(m) => W::I32Load8U(s(m)),
        W::I32Load16S(m) => W::I32Load16S(s(m)),
        W::I32Load16U(m) => W::I32Load16U(s(m)),
        W::I64Load8S(m) => W::I64Load8S(s(m)),
        W::I64Load8U(m) => W::I64Load8U(s(m)),
        W::I64Load16S(m) => W::I64Load16S(s(m)),
        W::I64Load16U(m) => W::I64Load16U(s(m)),
        W::I64Load32S(m) => W::I64Load32S(s(m)),
        W::I64Load32U(m) => W::I64Load32U(s(m)),
        W::I32Store(m) => W::I32Store(s(m)),
        W::I64Store(m) => W::I64Store(s(m)),
        W::F32Store(m) => W::F32Store(s(m)),
        W::F64Store(m) => W::F64Store(s(m)),
        W::I32Store8(m) => W::I32Store8(s(m)),
        W::I32Store16(m) => W::I32Store16(s(m)),
        W::I64Store8(m) => W::I64Store8(s(m)),
        W::I64Store16(m) => W::I64Store16(s(m)),
        W::I64Store32(m) => W::I64Store32(s(m)),
        W::V128Load(m) => W::V128Load(s(m)),
        W::V128Store(m) => W::V128Store(s(m)),
        // The SMP exclusive forms (`emit_load_excl` / `emit_store_excl`).
        W::I32AtomicLoad(m) => W::I32AtomicLoad(s(m)),
        W::I32AtomicLoad8U(m) => W::I32AtomicLoad8U(s(m)),
        W::I32AtomicLoad16U(m) => W::I32AtomicLoad16U(s(m)),
        W::I64AtomicLoad(m) => W::I64AtomicLoad(s(m)),
        // The lightweight mutex's owner word (`emit_lock_take_smp`). Missing at first, and
        // the owner landed `host_off` bytes BELOW the work area: every inline take left the
        // owner reading NO_OWNER, and the next recursive take parked the title's main thread
        // on its own mutex at boot.
        W::I32AtomicStore(m) => W::I32AtomicStore(s(m)),
        W::I64AtomicStore(m) => W::I64AtomicStore(s(m)),
        W::I32AtomicRmwCmpxchg(m) => W::I32AtomicRmwCmpxchg(s(m)),
        W::I32AtomicRmw8CmpxchgU(m) => W::I32AtomicRmw8CmpxchgU(s(m)),
        W::I32AtomicRmw16CmpxchgU(m) => W::I32AtomicRmw16CmpxchgU(s(m)),
        W::I64AtomicRmwCmpxchg(m) => W::I64AtomicRmwCmpxchg(s(m)),
        W::MemoryCopy { .. } | W::MemoryFill(_) | W::MemoryInit { .. } => {
            // Stack-addressed: shifted at the site with `emit_host_off`, never here.
            return None;
        }
        _ => return None,
    })
}

/// Add the host offset to the linear address on top of the stack, for a bulk memory
/// operation (`memory.copy` / `memory.fill`), whose addresses carry no immediate. Emits
/// nothing when there is no offset, so a self-contained module is byte-for-byte what it was.
/// UNTOLLED: the offset is where the memory happens to sit, not guest work, and the guest
/// clock must read the same under either memory layout.
fn emit_host_off(f: &mut Body) {
    let h = host_off();
    if h == 0 {
        return;
    }
    f.untolled(&W::I32Const(h as i32));
    f.untolled(&W::I32Add);
}

/// Turn guest-store dirty tracking on or off for modules emitted on this thread after
/// this call, overriding both the default and `VITASLOP_DIRTY_PAGES`. The one caller
/// that needs it is a test asking for a build WITHOUT a map.
pub fn set_dirty_tracking(on: bool) {
    DIRTY_TRACKING.with(|c| c.set(u8::from(on)));
}

/// Does this build mark guest stores? ON unless `VITASLOP_DIRTY_PAGES=0` says otherwise
/// - see the block comment above for what it is worth and why it is the default.
///
/// VALUE-sensitive, not presence-only: this is an A/B ARM, and `knobs::flag`'s
/// presence-only reading has already cost this project a whole measurement (a browser
/// arm typed `=0` was the ON build and both arms were identical). Anything but `0` is on.
pub fn dirty_tracking() -> bool {
    use std::sync::OnceLock;
    static FROM_ENV: OnceLock<bool> = OnceLock::new();
    match DIRTY_TRACKING.with(|c| c.get()) {
        u8::MAX => *FROM_ENV.get_or_init(|| {
            !matches!(std::env::var("VITASLOP_DIRTY_PAGES").as_deref(), Ok("0"))
        }),
        n => n != 0,
    }
}

/// Log2 of the dirty map's granule. 4 KB, the wasm page, so a page index is a plain
/// `addr >> 12` and the runtime's page arithmetic needs no second unit.
pub const DIRTY_SHIFT: u32 = 12;

/// The dirty map's granule in BYTES, and the exact ceiling on a coalesced mark's extent -
/// see [`plan_dirty_run`].
pub const DIRTY_PAGE_BYTES: i64 = 1 << DIRTY_SHIFT;

thread_local! {
    /// Whether modules emitted on this thread coalesce the marks of a straight-line run of
    /// stores ([`plan_dirty_run`]). `u8::MAX` is the "never set" sentinel, exactly as for
    /// [`DIRTY_TRACKING`].
    static DIRTY_RUN_MARKS: std::cell::Cell<u8> = const { std::cell::Cell::new(u8::MAX) };
}

/// Turn the coalesced run-mark on or off for modules emitted on this thread after this
/// call, overriding both the default and `VITASLOP_DIRTY_RUN_MARK`.
pub fn set_dirty_run_marks(on: bool) {
    DIRTY_RUN_MARKS.with(|c| c.set(u8::from(on)));
}

/// Does this build coalesce the marks of a store run? ON unless
/// `VITASLOP_DIRTY_RUN_MARK=0` says otherwise.
///
/// VALUE-sensitive for the same reason [`dirty_tracking`] is: this is an A/B ARM, and one
/// spelled `=0` that reads as ON has already cost this project a whole measurement.
pub fn dirty_run_marks() -> bool {
    use std::sync::OnceLock;
    static FROM_ENV: OnceLock<bool> = OnceLock::new();
    match DIRTY_RUN_MARKS.with(|c| c.get()) {
        u8::MAX => *FROM_ENV.get_or_init(|| {
            !matches!(emit_var("VITASLOP_DIRTY_RUN_MARK").as_deref(), Ok("0"))
        }),
        n => n != 0,
    }
}

/// A store address of the form `Rn`, `Rn + imm` or `Rn - imm`, as `(base register, byte
/// offset)`. Anything else - a shifted index, a register offset, a loaded pointer - has no
/// compile-time relationship to its neighbours and gets `None`.
fn reg_plus_imm(v: &Value) -> Option<(u8, i32)> {
    match v {
        Value::Reg(r) => Some((*r, 0)),
        Value::Bin(crate::ir::BinOp::Add, a, b) => match (&**a, &**b) {
            (Value::Reg(r), Value::Imm(i)) | (Value::Imm(i), Value::Reg(r)) => {
                Some((*r, *i as i32))
            }
            _ => None,
        },
        Value::Bin(crate::ir::BinOp::Sub, a, b) => match (&**a, &**b) {
            (Value::Reg(r), Value::Imm(i)) => Some((*r, (*i as i32).wrapping_neg())),
            _ => None,
        },
        _ => None,
    }
}

/// `(base register, byte offset, width)` for a statement that STORES to guest memory
/// through a base-plus-constant address. `None` for anything else, including a load.
fn store_extent(s: &Stmt) -> Option<(u8, i32, i32)> {
    match s {
        Stmt::Store { addr, size, .. } => {
            let n = match size {
                MemSize::Byte => 1,
                MemSize::Half => 2,
                MemSize::Word => 4,
            };
            reg_plus_imm(addr).map(|(r, o)| (r, o, n))
        }
        Stmt::VfpMem { reg, addr, load: false } => {
            let n = match reg {
                crate::ir::VfpReg::S(_) => 4,
                crate::ir::VfpReg::D(_) => 8,
            };
            reg_plus_imm(addr).map(|(r, o)| (r, o, n))
        }
        _ => None,
    }
}

/// >>> WHICH STORES IN A STATEMENT RUN NEED NO MARK OF THEIR OWN, because a mark one of
/// > > > their neighbours already emitted covers them exactly.
///
/// A `push {r4-r11,lr}` is nine `Stmt::Store`s at `sp+0 .. sp+32`, and today each one
/// emits the seven operators of [`emit_dirty_mark`] - 63 operators to record what is at
/// most two page stamps, and usually one. Same for `stm`, `vpush`, `vstm` and any
/// compiler-emitted run of spills off one base.
///
/// # The argument, which is the READER's own overhang argument widened
/// [`emit_dirty_mark`] stamps the page a store STARTS in, and a reader looks ONE page
/// below its range because "the largest translated store is 8 bytes, so a store reaching
/// into page P started in P or P-1". The only thing that number does is bound the extent a
/// single stamp is allowed to cover. Widen it to a full page and the same sentence still
/// holds: an extent of at most [`DIRTY_PAGE_BYTES`] starting anywhere in page P ends in P
/// or P+1, so a reader that looks one page below still misses nothing.
///
/// So a store may skip its mark when an EARLIER store in the same run stamped an address
/// at or below it and the two, plus this store's own width, span no more than a page:
///
/// * `d = this.offset - anchor.offset` must be `>= 0` - the stamp has to be on the LOWEST
///   address of the covered extent, or the reader's one-page look-below is on the wrong
///   side of it.
/// * `d + this.width <= 4096` - the extent the one stamp stands for.
/// * Same BASE REGISTER, and nothing between them may write it. Two offsets off two
///   different bases have no compile-time distance at all.
///
/// # What breaks the run, and why the list is short on purpose
/// The anchor is dropped by ANY statement other than a store, a VFP load or a `SetReg` of
/// some other register. That is far more conservative than the addressing argument needs,
/// and it is what makes the EPOCH argument hold: the stamp carries the epoch as it stood
/// at the anchor, and the epoch changes only inside a host call
/// ([`crate::emit::emit_dirty_mark`]'s doc, and `GuestMemory::bump_dirty_epoch`, which is
/// reached only from an import handler). A run containing no `Import`, `Svc`, `Call`,
/// `CallIndirect` or `Guard` cannot have crossed one, and the guest is single-executor in
/// both engines - one OS thread with one fiber live natively, one worker with JSPI in the
/// browser - so no OTHER thread can bump it underneath either.
///
/// Widen either list only with a reason. An elided mark that should not have been is a
/// texture the host believes it has already uploaded, drawn from bytes the guest has since
/// overwritten - the same failure [`emit_dirty_range`] exists to prevent, and it surfaces
/// frames later as stale pixels.
///
/// # >>> A STORE WHOSE BASE IS SP CARRIES NO MARK AT ALL - THE HOST STAMPS THE STACKS
/// A prologue, a spill, a local: SP-relative stores were three quarters of what the marks
/// cost. MEASURED (desktop browser, a football title's match, SMP): the main thread retired
/// 455 -> 495 guest MIPS (+8.6%) with them gone, against 508 with every mark gone. Under SMP
/// the run coalescer below is off, so before this every one of them paid the tested mark.
///
/// The transpiler cannot know that no GXM-visible buffer is on a stack - a title assembling a
/// few UI vertices in a stack array and handing them to `sceGxmDraw` is ordinary code - so it
/// does not claim that. The HOST does the marking instead: it keeps every stack it hands out
/// (`GuestStacks`) and stamps their pages with every epoch it advances to
/// (`TextureSnapshots::stamp_stacks`), so a stack page reads as stored-into against every stamp
/// anyone holds. A buffer on a stack is then re-read exactly as if the guest had stored into it
/// that scene, which is the conservative answer, and nothing else changes. (A census of all 13
/// titles found one GXM read overlapping a stack in ~100 M: a fixed-size uniform window running
/// 368 bytes into the bottom of one. No title's SP left the stacks the host knows of.)
///
/// What it rests on: an SP-relative address lies in a stack the host handed out. A title that
/// pointed SP at a buffer of its own would break that; none was seen. `VITASLOP_DIRTY_SP_MARKS=1`
/// is the arm back to marking them.
///
/// Also rejected: HOISTING the epoch load into a local per run. The epoch genuinely cannot
/// change outside a host call, so it is sound over exactly the runs this analysis already
/// identifies - but it replaces two operators (`i32.const 0`, `i32.load8_u`) with one
/// (`local.get`) and costs three to set up, so it needs four unrelated stores in a run to
/// break even and it saves 1 operator of 7 where this saves all 7. It is strictly the
/// smaller half of the same idea; take it only if a run census ever says the long runs are
/// mostly to SCATTERED addresses.
fn plan_dirty_run(f: &mut Body, stmts: &[Stmt]) -> Vec<bool> {
    let mut out = vec![false; stmts.len()];
    // NOT under SMP: the argument below needs the epoch to be unable to move inside a run, and
    // with guest threads on other workers the HOST can bump it (at a present) while this run
    // executes. Every store then carries its own mark, read at its own moment.
    let on = dirty_run_marks() && !smp();
    // The lowest address stamped by the run so far, as `(base register, offset)`.
    let mut anchor: Option<(u8, i32)> = None;
    for (i, s) in stmts.iter().enumerate() {
        match s {
            Stmt::Store { .. } | Stmt::VfpMem { load: false, .. } => match store_extent(s) {
                Some((b, o, n)) => {
                    // SP-relative: no mark, the host stamps the stacks (see above). Counted in
                    // both arms, for the `dirty_sp_stores` report.
                    if b == 13 {
                        f.dirty_sp_stores += 1;
                        if !dirty_sp_marks() {
                            out[i] = true;
                            continue;
                        }
                    }
                    if let Some((ab, ao)) = anchor
                        && ab == b
                    {
                        let d = o.wrapping_sub(ao);
                        if on && d >= 0 && i64::from(d) + i64::from(n) <= DIRTY_PAGE_BYTES {
                            out[i] = true;
                            continue;
                        }
                    }
                    anchor = Some((b, o));
                }
                // A store this analysis cannot place. It stamps its own page as always,
                // but it says nothing about where the next one lands.
                None => anchor = None,
            },
            // A VFP LOAD writes a VFP register and no core register, so the base survives.
            Stmt::VfpMem { load: true, .. } => {}
            // A core-register write ends the run only if it is the base itself.
            Stmt::SetReg(r, _) => {
                if anchor.is_some_and(|(b, _)| b == *r) {
                    anchor = None;
                }
            }
            _ => anchor = None,
        }
    }
    out
}

/// Byte offset of the EPOCH within the dirty block. The block leads with it so a host
/// that knows `dirty_off` knows both.
pub const DIRTY_EPOCH_OFF: u64 = 0;

/// Byte offset of the page map within the dirty block: page `p`'s stamp is the byte at
/// `dirty_off + DIRTY_MAP_OFF + p`.
pub const DIRTY_MAP_OFF: u64 = 4;

/// Mark the page of the rebased address on top of the stack, LEAVING that address on
/// the stack for the store that follows.
///
/// Seven operators, all [`untolled`](Body::untolled) - this is host bookkeeping, not
/// guest work, and billing it would charge the game clock for something only one
/// engine does.
///
/// # It stamps an EPOCH, not a flag, and that is what makes it exact
/// A flag would have to be cleared by whoever reads it, and readers here are
/// per-TEXTURE while the granule is a page: two textures sharing one page would clear
/// each other's evidence, and the second would serve stale pixels. So the guest writes
/// the CURRENT EPOCH - a byte the host keeps in linear memory just below the map - and
/// nothing is ever cleared. A reader asks "was any of my pages stamped at or after the
/// epoch I recorded when I last read these bytes?", which is a question every reader
/// can answer independently and none can spoil for another.
///
/// The epoch lives in linear MEMORY rather than a global because a guest thread is its
/// own module instance: a global would be per-thread, and a store on one thread has to
/// be visible to a reader that ran on another.
///
/// # The address is the store's START, and that is exactly enough
/// A store spanning a page boundary stamps only the page it STARTS in. It is not
/// widened here, because the widening costs as much again on the hottest path in the
/// module and the reader can do it for free: the largest translated store is 8 bytes
/// (`i64.store`, a VFP double), so a store that reaches into page P can only have
/// started in P or P-1. A reader asking about pages `[first, last]` therefore reads
/// `[first - 1, last]` and misses nothing. `GuestMemory::take_dirty` does that, and
/// says so.
fn emit_dirty_mark(f: &mut Body, addr_local: u32) {
    let off = DIRTY_OFF.with(|c| c.get());
    if off == 0 {
        return;
    }
    // A store a preceding mark in this same run already covers ([`plan_dirty_run`]). The
    // address is on the stack and stays there untouched, which is exactly the shape the
    // no-map path above leaves behind.
    if f.dirty_covered {
        f.dirty_marks_elided += 1;
        return;
    }
    f.dirty_marks += 1;
    let mark = f.unbilled_mark();
    let map = MemArg { offset: off + DIRTY_MAP_OFF, align: 0, memory_index: 0 };
    let epoch = MemArg { offset: off + DIRTY_EPOCH_OFF, align: 0, memory_index: 0 };
    f.untolled(&W::LocalTee(addr_local));
    if dirty_mark_tested() {
        // map[page] != epoch ? map[page] = epoch : nothing. See [`dirty_mark_tested`].
        f.untolled(&W::I32Const(DIRTY_SHIFT as i32));
        f.untolled(&W::I32ShrU);
        f.untolled(&W::I32Load8U(map));
        f.untolled(&W::I32Const(0));
        f.untolled(&W::I32Load8U(epoch));
        f.untolled(&W::I32Ne);
        f.untolled(&W::If(BlockType::Empty));
        f.untolled(&W::LocalGet(addr_local));
        f.untolled(&W::I32Const(DIRTY_SHIFT as i32));
        f.untolled(&W::I32ShrU);
        f.untolled(&W::I32Const(0));
        f.untolled(&W::I32Load8U(epoch));
        f.untolled(&W::I32Store8(map));
        f.untolled(&W::End);
    } else {
        f.untolled(&W::I32Const(DIRTY_SHIFT as i32));
        f.untolled(&W::I32ShrU);
        f.untolled(&W::I32Const(0));
        f.untolled(&W::I32Load8U(epoch));
        f.untolled(&W::I32Store8(map));
    }
    f.untolled(&W::LocalGet(addr_local));
    f.charge_unbilled_dirty(mark);
}

/// >>> UNDER SMP THE MARK IS WRITTEN ONLY WHEN THE BYTE DIFFERS FROM THE EPOCH.
///
/// One map byte covers a 4 KB page, so one 64-byte CACHE LINE of the map covers 256 KB of
/// guest memory - every thread's stack, the title's heap neighbourhoods. An unconditional
/// `store8` of a byte that already holds the epoch changes nothing, but it still takes that
/// line EXCLUSIVE, and with guest threads storing on several cores at once every store pulls
/// the line from the core that stamped it last: false sharing on the hottest path in a module.
/// MEASURED symptom (phone, an arcade fighter's fight, 10-02): the same render thread's guest work took
/// 2.5 ms a frame on ONE worker and 6-10 ms on three, while a bare compute benchmark on the
/// same phone lost only 10-30% per worker under the same concurrency (job 372). A load keeps
/// the line SHARED on every core; the store happens once per page per epoch.
///
/// The map's contents are the same either way (a store of an equal byte is a no-op), so
/// readers see exactly what they did. ON for SMP builds; `VITASLOP_DIRTY_MARK_TEST=0` is the
/// arm back to the unconditional store. The one-thread build keeps the unconditional form: it
/// has no second core to share a line with, and the test costs it a load and a branch.
fn dirty_mark_tested() -> bool {
    use std::sync::OnceLock;
    static FROM_ENV: OnceLock<bool> = OnceLock::new();
    smp()
        && match DIRTY_MARK_TEST.with(|c| c.get()) {
            u8::MAX => *FROM_ENV.get_or_init(|| !matches!(emit_var("VITASLOP_DIRTY_MARK_TEST").as_deref(), Ok("0"))),
            n => n != 0,
        }
}

thread_local! {
    /// [`set_dirty_mark_tested`]'s override; `u8::MAX` = not set, read the environment.
    static DIRTY_MARK_TEST: std::cell::Cell<u8> = const { std::cell::Cell::new(u8::MAX) };
}

/// Override [`dirty_mark_tested`] for modules emitted on this thread - the browser's route to
/// the `VITASLOP_DIRTY_MARK_TEST` arm, which has no environment to read.
pub fn set_dirty_mark_tested(on: bool) {
    DIRTY_MARK_TEST.with(|c| c.set(u8::from(on)));
}

/// Stamp every page `[addr_local, addr_local + len_local)` touches with the current epoch,
/// for an inline form that writes a RANGE rather than a word. Consumes nothing from the
/// stack and leaves nothing on it.
///
/// # Why the single-address mark cannot serve
/// [`emit_dirty_mark`] stamps only the page the address starts in, and that is exact ONLY
/// because the largest translated store is eight bytes, so a reader that also looks one page
/// below misses nothing. A form whose length the guest chooses breaks that argument outright:
/// a 64 KB `memcpy` crosses sixteen pages and stamping the first would report the other
/// fifteen as untouched. What that produces is not an error - it is a texture the host
/// believes it has already uploaded, drawn from bytes the guest has since overwritten
/// ([[vitaslop-guest-store-stamps]]).
///
/// The host's own writes already stamp the same range (`SharedView::stamp_written`), so this
/// is not a new contract - it is the emitted side of one that exists, and an inline form that
/// skipped it would be the first writer of guest memory that stamps nothing.
///
/// # Which inline forms owe a stamp
/// Only the ones that can write where a TEXTURE SNAPSHOT might be looking. The storing forms
/// above ([`crate::InlineOp::StoreArg`] and its neighbours) all write into a structure the
/// guest has handed to GXM or the kernel as private state - a context block, a lightweight
/// mutex work area, a `SceKernelSysClock` - which is never a texture's own bytes, so they
/// stamp nothing and cost nothing. A form that writes wherever the guest points it has no
/// such argument available and must stamp. Widen that judgement only with a reason, not by
/// analogy: an unstamped write to texture memory is a stale picture with nothing reporting.
///
/// Untolled throughout, like [`emit_dirty_mark`] and for the same reason: this is host
/// bookkeeping that only one engine does, and billing it would charge the game clock for it.
fn emit_dirty_range(f: &mut Body, addr_local: u32, len_local: u32) {
    let off = DIRTY_OFF.with(|c| c.get());
    if off == 0 {
        return;
    }
    // A zero-length write touches no page, and `last = addr + len - 1` would underflow into
    // a stamp of the whole map. The guard is a branch rather than a clamp because zero is a
    // real case (`memcpy(d, s, 0)` is legal C and the handler accepts it), not an error.
    let mark = f.unbilled_mark();
    f.untolled(&W::LocalGet(len_local));
    f.untolled(&W::If(BlockType::Empty));
    // dest = map + (addr >> DIRTY_SHIFT). `memory.fill` takes its address from the stack
    // with no immediate offset, so the block base is added here rather than ridden in a
    // MemArg the way the single-page mark rides it.
    f.untolled(&W::LocalGet(addr_local));
    f.untolled(&W::I32Const(DIRTY_SHIFT as i32));
    f.untolled(&W::I32ShrU);
    f.untolled(&W::I32Const((off + DIRTY_MAP_OFF + host_off()) as i32));
    f.untolled(&W::I32Add);
    // value = the current epoch, read from its own word just below the map.
    f.untolled(&W::I32Const(0));
    f.untolled(&W::I32Load8U(MemArg { offset: off + DIRTY_EPOCH_OFF, align: 0, memory_index: 0 }));
    // count = ((addr + len - 1) >> SHIFT) - (addr >> SHIFT) + 1, the pages the range spans.
    f.untolled(&W::LocalGet(addr_local));
    f.untolled(&W::LocalGet(len_local));
    f.untolled(&W::I32Add);
    f.untolled(&W::I32Const(1));
    f.untolled(&W::I32Sub);
    f.untolled(&W::I32Const(DIRTY_SHIFT as i32));
    f.untolled(&W::I32ShrU);
    f.untolled(&W::LocalGet(addr_local));
    f.untolled(&W::I32Const(DIRTY_SHIFT as i32));
    f.untolled(&W::I32ShrU);
    f.untolled(&W::I32Sub);
    f.untolled(&W::I32Const(1));
    f.untolled(&W::I32Add);
    f.untolled(&W::MemoryFill(0));
    f.untolled(&W::End);
    f.charge_unbilled_dirty(mark);
}


// --- emit-time diagnostic knobs on a platform with no environment -----------------
//
// >>> WHY THIS SEAM EXISTS AT ALL.
// Every knob below is read at TRANSPILE time, and in the browser the transpile happens in a
// throwaway worker with no environment: `std::env::var` there always returns `NotPresent`. So
// the whole emit-time diagnostic family - the store and read watchpoints, the block tracer,
// guest-PC tracking - could only ever be pointed at the DESKTOP. That is exactly backwards
// for the questions they answer: a fault the desktop does not reproduce is the case where
// they are the only instruments there are, and it is the case they could not be used on.
//
// The override is a thread-local map because emission is single-threaded per module while a
// test binary may emit several modules at once, and a process-wide latch would let whichever
// one ran first decide for all of them. `ANY_OVERRIDE` keeps an unset build's reads to one
// relaxed atomic load, so an ordinary transpile pays nothing measurable and stays byte-identical.
thread_local! {
    static EMIT_KNOBS: std::cell::RefCell<std::collections::HashMap<String, String>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}
static ANY_EMIT_KNOB: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set one emit-time diagnostic knob for this thread, as if the environment carried it.
/// The value is the same string the environment would hold, so a browser run and a desktop
/// run spell every knob identically and a knob set copied between them cannot mean two things.
pub fn set_emit_knob(name: &str, value: &str) {
    ANY_EMIT_KNOB.store(true, std::sync::atomic::Ordering::Relaxed);
    EMIT_KNOBS.with(|m| m.borrow_mut().insert(name.to_string(), value.to_string()));
}

/// Read an emit-time knob: this thread's override if one is set, else the environment.
fn emit_var(name: &str) -> Result<String, std::env::VarError> {
    if ANY_EMIT_KNOB.load(std::sync::atomic::Ordering::Relaxed)
        && let Some(v) = EMIT_KNOBS.with(|m| m.borrow().get(name).cloned())
    {
        return Ok(v);
    }
    std::env::var(name)
}

/// The emit-time knobs [`set_emit_knob`] accepts, so a caller that forwards a whole table
/// can ask for exactly the ones that mean something here - and so a typo in a run script
/// becomes a refusal instead of a silently-off instrument.
pub const EMIT_KNOBS_OVERRIDABLE: &[&str] = &[
    "VITASLOP_WATCH_STORE",
    "VITASLOP_WATCH_STORE_LOG",
    "VITASLOP_WATCH_STORE_NZ",
    "VITASLOP_WATCH_STORE_SKIP",
    "VITASLOP_WATCH_STORE_ARM",
    "VITASLOP_WATCH_READ",
    "VITASLOP_WATCH_READ_SKIP",
    "VITASLOP_ARM_AT_FRAME",
    // Read at LINK time by the runtime (`vita::smp_lwmutex_inline`), but it decides which
    // inline form is emitted, so it has to name the module in the transpile cache.
    "VITASLOP_SMP_LWMUTEX_INLINE",
    // `1`: mark SP-relative stores (`plan_dirty_run`) - the arm back from host stack stamping.
    "VITASLOP_DIRTY_SP_MARKS",
    // `0`: every function keeps the `br_table` dispatch loop (`structured`).
    "VITASLOP_STRUCTURED_CF",
];

/// Diagnostic store watchpoint. When `VITASLOP_WATCH_STORE=<hex guest addr>` is set
/// at transpile time, every word store to that exact guest address is preceded by an
/// `unreachable`, so the first writer traps with a full wasm backtrace (and the
/// stored value is visible in the register dump). Used to catch which code path
/// writes - or fails to write - a specific object field (e.g. a NULL vtable slot).
/// Cached once; parsing happens at emit time only, never at guest runtime.
///
/// **WHAT IT COVERS, because its silence is evidence and a stale list makes that evidence
/// wrong.** Scalar [`crate::ir::Stmt::Store`]; VFP single and double stores
/// (`Stmt::VfpMem`, [`emit_vfp_mem`]); NEON element stores (`NeonStmt::ElemMem`); the
/// inlined bulk primitives `sceClibMemcpy` / `sceClibMemset`, which become `memory.copy` /
/// `memory.fill` ([`emit_watch_store_extent`]); and every inline host lowering that writes
/// guest memory ([`emit_watch_store_inline`]). The vector forms used to pass UNSEEN and no
/// longer do - a comment saying otherwise sends a reader hunting a blind spot that was closed,
/// which is its own kind of wrong answer.
///
/// What is still NOT here is a write made by a HOST CALL, which never becomes guest code at
/// all: that is `VITASLOP_HOST_WRITE_WATCH`'s half. **A silent run of this watchpoint means
/// no GUEST instruction wrote the address - it does NOT mean nothing did.** Run both before
/// concluding an address is never written.
///
/// **The failure mode is the dangerous one**: a silent watchpoint reads as "nothing ever
/// wrote this address", which is indistinguishable from the LOST STORE such a watchpoint
/// is usually deployed to hunt. An instrument whose failure imitates its subject has to
/// say so out loud rather than return an empty log.
fn watch_store_addr() -> Option<u32> {
    use std::sync::OnceLock;
    static CELL: OnceLock<Option<u32>> = OnceLock::new();
    *CELL.get_or_init(|| {
        let parsed = emit_var("VITASLOP_WATCH_STORE").ok().and_then(|s| {
            u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()
        });
        // SAY THAT IT PARSED. A run that prints nothing is the watchpoint's ONLY output when the
        // address is never written - and it is also its output when the knob never reached the
        // transpiler, or was spelled in a form this parser drops. Those two readings send an
        // investigation in opposite directions, and the second one silently confirms whatever
        // the first was hoping for. [[vitaslop-instrument-failure-imitating-its-subject]]
        match (emit_var("VITASLOP_WATCH_STORE"), parsed) {
            (Ok(_), Some(a)) => eprintln!(
                "watch store: ARMED at {a:#010x}. EVERY HIT IS PRINTED AS A `[trace]` LINE, not as a \
                 `watch store` one - grepping for the latter reads a working watchpoint as a silent \
                 one, and it has. Silence across BOTH is what means no instrumented write covered \
                 the address."
            ),
            (Ok(raw), None) => eprintln!(
                "watch store: VITASLOP_WATCH_STORE={raw:?} is not a hex address - THE WATCHPOINT \
                 IS OFF, and its silence says nothing about who writes what"
            ),
            _ => {}
        }
        parsed
    })
}

/// Say ONCE that a watched store site was actually EMITTED into the guest's code.
///
/// [`watch_store_addr`] proves the knob arrived; this proves it reached codegen. A watchpoint
/// armed after the guest's functions are already transpiled instruments nothing, and looks
/// exactly like an address nobody writes.
fn note_watch_store_site() {
    use std::sync::atomic::{AtomicBool, Ordering};
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        eprintln!("watch store: first guest store site instrumented - codegen is carrying the check");
    }
}

/// Say ONCE, when a store watchpoint is armed alongside a VALUE PREDICATE that a vector
/// store cannot honour, that such stores are matched on address alone.
///
/// The vector stores themselves ARE instrumented now (see [`emit_watch_store_range`]); what
/// cannot be carried over is `_NZ` / `_ARM`, because a store of eight bytes has no single word
/// to compare against zero. Ignoring the predicate silently would make an `_ARM` run report a
/// match it never asked for, so the run says which rule it actually applied.
fn warn_watch_store_vector_predicate(kind: &str) {
    use std::sync::atomic::{AtomicBool, Ordering};
    static SAID: AtomicBool = AtomicBool::new(false);
    if watch_store_addr().is_none() || !(watch_store_nonzero() || watch_store_arm_mode()) {
        return;
    }
    if SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    eprintln!(
        "VITASLOP_WATCH_STORE is armed with a VALUE predicate (_NZ or _ARM), but this module \
         also emits {kind} stores, which have no single word to test. Those stores are matched \
         on ADDRESS ALONE - the value predicate applies to scalar stores only."
    );
}

/// Emit the store-watchpoint check for a VECTOR store of `len` bytes whose guest offset
/// (address minus `base`) is already in `L_T0` and still on the stack beneath.
///
/// # Why this is a RANGE test where the scalar one is an equality
/// A vector store writes several words at once, and the word the watchpoint is aimed at is
/// rarely the first of them. Matching only the base address would instrument the store and
/// still miss the write, which is the worst of both - an instrument that looks present and
/// reports nothing. The watched address matches when it lies anywhere inside `[offset, offset
/// + len)`.
///
/// Emits nothing at all when no watchpoint is set, so an ordinary build is unchanged.
fn emit_watch_store_range(f: &mut Body, base: u32, len: u32, func_addr: u32) {
    emit_watch_store_extent(f, base, WatchExtent::Const(len), func_addr);
}

/// How many bytes a watched write covers: a constant for an ordinary or vector store, or a
/// LOCAL for a bulk primitive whose length is only known at run time.
enum WatchExtent {
    Const(u32),
    Local(u32),
}

/// The store watchpoint over `[<addr_local> + at, + len)`, for an INLINED HOST CALL.
///
/// # Why every inline form needs this
/// An `InlineLowering` that writes guest memory is invisible to BOTH watchpoints: it is not a
/// guest `Stmt::Store`, so `VITASLOP_WATCH_STORE` never wrapped it, and it never reaches the
/// host, so `VITASLOP_HOST_WRITE_WATCH` never saw it either. Every such site therefore
/// answered "nobody writes this address" for a word a host call writes on every frame - and
/// that silence is indistinguishable from the address being static data. Three earlier
/// instruments in this engine failed the same way (the NEON blind spot, the per-thread skip
/// counter, the uncontended LwMutex take), which is why this is fixed at every site at once
/// rather than at the one that happened to be asked about.
/// [[vitaslop-instrument-failure-imitating-its-subject]]
fn emit_watch_store_inline(f: &mut Body, base: u32, addr_local: u32, at: u32, len: u32, index: u32) {
    let Some(w) = watch_store_addr() else { return };
    // The watched offset, moved back by the store's own constant displacement, so the test is
    // the same `local <= target < local + len` the other forms use.
    let target = w.wrapping_sub(base).wrapping_sub(at) as i32;
    f.instruction(&W::LocalGet(addr_local));
    f.instruction(&W::I32Const(target));
    f.instruction(&W::I32LeU);
    f.instruction(&W::I32Const(target));
    f.instruction(&W::LocalGet(addr_local));
    f.instruction(&W::I32Const(len as i32));
    f.instruction(&W::I32Add);
    f.instruction(&W::I32LtU);
    f.instruction(&W::I32And);
    and_armed(f);
    f.instruction(&W::If(BlockType::Empty));
    if watch_store_log() {
        f.instruction(&W::I32Const((BULK_WATCH_TAG | index) as i32));
        f.instruction(&W::Call(SVC_FUNC));
    } else {
        count_and_trap_past_skip(f);
    }
    f.instruction(&W::End);
}

/// `InlineLowering::BindState`'s PER-SLOT copy: `bytes / stride` slots from the arrays block
/// (`L_T2` + `src_off`) to the context block (`L_T0` + `dst_off`), each copied only when its
/// first word is non-zero - see `BindStateLayout::copy_slot_stride`. Uses `L_T3` as the slot
/// cursor and `L_SLOT` for the destination, so the watchpoint names the one slot written.
///
/// >>> PER-SLOT, SKIPPING THE EMPTY ONES. The handlers (`bind_precomputed_*_state`) walk the
/// same slots with the same test, because a slot of zeros is this engine's own default and not
/// an unbind the guest asked for.
///
/// A LOOP rather than sixteen unrolled slots: this lowering is emitted at every call site of
/// the bind, and a title binds states from many of them.
fn emit_bind_state_slot_copy(f: &mut Body, base: u32, src_off: u32, dst_off: u32, bytes: u32, stride: u32, index: u32) {
    // src = block + src_off + i. The add is left out at offset zero, so the first copy's
    // emitted code is exactly what it was before a second per-slot copy existed.
    let src = |f: &mut Body| {
        f.instruction(&W::LocalGet(L_T2));
        f.instruction(&W::LocalGet(L_T3));
        f.instruction(&W::I32Add);
        if src_off != 0 {
            f.instruction(&W::I32Const(src_off as i32));
            f.instruction(&W::I32Add);
        }
    };
    f.instruction(&W::I32Const(0));
    f.instruction(&W::LocalSet(L_T3));
    f.instruction(&W::Loop(BlockType::Empty));
    // The slot's FIRST WORD decides: it is the texture's (or buffer's) guest address, and zero
    // there is what every reader already treats as "this unit is unbound".
    src(f);
    f.instruction(&W::I32Load(mem_arg()));
    f.instruction(&W::I32Const(0));
    f.instruction(&W::I32Ne);
    f.instruction(&W::If(BlockType::Empty));
    // dst = ctx + dst_off + i, kept in a local so the watchpoint names THIS slot.
    f.instruction(&W::LocalGet(L_T0));
    f.instruction(&W::LocalGet(L_T3));
    f.instruction(&W::I32Add);
    f.instruction(&W::I32Const(dst_off as i32));
    f.instruction(&W::I32Add);
    f.instruction(&W::LocalSet(L_SLOT));
    emit_watch_store_inline(f, base, L_SLOT, 0, stride, index);
    f.instruction(&W::LocalGet(L_SLOT));
    emit_host_off(f);
    src(f);
    emit_host_off(f);
    f.instruction(&W::I32Const(stride as i32));
    f.instruction(&W::MemoryCopy { src_mem: 0, dst_mem: 0 });
    f.instruction(&W::End); // the non-empty test
    f.instruction(&W::LocalGet(L_T3));
    f.instruction(&W::I32Const(stride as i32));
    f.instruction(&W::I32Add);
    f.instruction(&W::LocalTee(L_T3));
    f.instruction(&W::I32Const(bytes as i32));
    f.instruction(&W::I32LtU);
    f.instruction(&W::BrIf(0));
    f.instruction(&W::End); // the loop
}

/// The shared body of [`emit_watch_store_range`], with the written extent either constant or
/// in a local. Expects the rebased destination offset in `L_T0`.
///
/// # Why the dynamic form has to exist
/// `sceClibMemcpy` and `sceClibMemset` are lowered INLINE to `memory.copy` / `memory.fill`
/// (see [`InlineLowering::Bulk`]). Those are neither a guest `Stmt::Store` - so
/// `VITASLOP_WATCH_STORE` never saw them - nor a host call - so `VITASLOP_HOST_WRITE_WATCH`
/// never saw them either. Both watchpoints exist precisely because each is blind where the
/// other sees, and a bulk primitive fell through the gap between them: a texture cleared by
/// an inlined memset reported NO WRITER AT ALL from either instrument, which reads as "this
/// buffer is static data" and is how a session goes looking for a file that does not exist.
/// [[vitaslop-instrument-failure-imitating-its-subject]]
fn emit_watch_store_extent(f: &mut Body, base: u32, len: WatchExtent, func_addr: u32) {
    let Some(w) = watch_store_addr() else { return };
    note_watch_store_site();
    let target = w.wrapping_sub(base) as i32;
    // offset <= target
    f.instruction(&W::LocalGet(L_T0));
    f.instruction(&W::I32Const(target));
    f.instruction(&W::I32LeU);
    // AND target < offset + len
    f.instruction(&W::I32Const(target));
    f.instruction(&W::LocalGet(L_T0));
    match len {
        WatchExtent::Const(n) => f.instruction(&W::I32Const(n as i32)),
        WatchExtent::Local(l) => f.instruction(&W::LocalGet(l)),
    };
    f.instruction(&W::I32Add);
    f.instruction(&W::I32LtU);
    f.instruction(&W::I32And);
    and_armed(f);
    f.instruction(&W::If(BlockType::Empty));
    if watch_store_log() {
        f.instruction(&W::I32Const(func_addr as i32));
        f.instruction(&W::Call(SVC_FUNC));
    } else {
        count_and_trap_past_skip(f);
    }
    f.instruction(&W::End);
}

/// When set alongside `VITASLOP_WATCH_STORE`, only a store of a non-zero value to
/// the watched address traps (so a memset-to-zero of a fresh allocation is skipped
/// and the trap pinpoints the code that writes the real value, e.g. a vtable set).
fn watch_store_nonzero() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| emit_var("VITASLOP_WATCH_STORE_NZ").is_ok())
}

/// Diagnostic read watchpoint. When `VITASLOP_WATCH_READ=<hex guest addr>` is set at
/// transpile time, every load whose address equals that exact guest address AND whose
/// loaded value is non-zero is preceded by an `unreachable`, so the first non-zero
/// reader traps with a full backtrace. Paired with `VITASLOP_TRACK_PC` this pinpoints
/// the exact guest instruction that consumes a field - the mirror of the store
/// watchpoint, used to find who reads a value (e.g. which code consumes an input-edge
/// field that no static reference reveals because the object is heap-allocated). The
/// non-zero filter skips the idle reads (a per-frame poll that sees 0) so the trap
/// lands on the consumer that actually acts on a set value. Zero cost when unset.
fn watch_read_addr() -> Option<(u32, u32)> {
    use std::sync::OnceLock;
    static CELL: OnceLock<Option<(u32, u32)>> = OnceLock::new();
    *CELL.get_or_init(|| {
        let hex = |t: &str| u32::from_str_radix(t.trim().trim_start_matches("0x"), 16).ok();
        // `LO-HI` is a HALF-OPEN RANGE, and it is the form the question usually wants. A probe
        // buffer is indexed `base + row*pitch + col*4`, and the caller rarely knows which texel
        // a title picks - so a watch on one exact address answers "not that one", which reads
        // far too easily as "the guest does not read this buffer". A range says whether the
        // buffer is read AT ALL, which is the fact a CPU-read claim actually rests on.
        let parsed = emit_var("VITASLOP_WATCH_READ").ok().and_then(|s| match s.split_once('-') {
            Some((lo, hi)) => Some((hex(lo)?, hex(hi)?)),
            None => hex(&s).map(|a| (a, a.wrapping_add(1))),
        });
        // SAY THAT IT PARSED, for the reason spelled out on the STORE watchpoint above. This
        // side said NOTHING AT ALL - not that the knob arrived, not that codegen emitted the
        // check - so a run that finished normally was indistinguishable from a watchpoint that
        // was never armed, and it WAS read as an answer.
        // [[vitaslop-instrument-failure-imitating-its-subject]]
        match (emit_var("VITASLOP_WATCH_READ"), parsed) {
            (Ok(_), Some((lo, hi))) => eprintln!(
                "watch read: ARMED over {lo:#010x}..{hi:#010x} - the first matching load TRAPS, so a \
                 run that finishes normally means no instrumented load ever read that range"
            ),
            (Ok(raw), None) => eprintln!(
                "watch read: VITASLOP_WATCH_READ={raw:?} is neither a hex address nor LO-HI - THE \
                 WATCHPOINT IS OFF, and its silence says nothing about who reads what"
            ),
            _ => {}
        }
        parsed
    })
}

/// Say ONCE that a watched LOAD site was actually emitted into the guest's code - the read
/// watchpoint's half of [`note_watch_store_site`], and it exists for the same reason.
fn note_watch_read_site() {
    use std::sync::atomic::{AtomicBool, Ordering};
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        eprintln!("watch read: first guest load site instrumented - codegen is carrying the check");
    }
}

/// When set alongside `VITASLOP_WATCH_READ`, only a load of a non-zero value from the
/// watched address traps (skip idle polls that see 0). Default (unset) traps on the
/// first read of any value, which confirms whether the consumer runs at all.
fn watch_read_nonzero() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| std::env::var("VITASLOP_WATCH_READ_NZ").is_ok())
}

/// When `VITASLOP_WASM_NAMES` is set, emit a wasm `name` custom section labelling
/// every function with its guest address (`g_<addr>`), so a wasmtime trap backtrace
/// prints the guest function directly instead of a bare module index that has to be
/// hand-mapped. Purely a debugging aid: the name section is never touched during
/// execution (zero runtime cost), but it grows the module by ~1.5% and adds a small
/// per-instantiation parse, so it stays off for shipped builds. Cached once; the
/// module is byte-identical to a normal build when unset.
///
/// >>> BROWSER-REACHABLE, because a V8 CPU PROFILE is the honest instrument for the inside
/// > > > of a frame and it reports a nameless guest function as `wasm-function[8719]`. With the
/// > > > section on, the same sample reads `g_812e9ac0` and the hot guest function can be
/// > > > disassembled. Without it the profiler can say a single guest function is 30% of all guest
/// > > > CPU and not say WHICH.
pub fn emit_wasm_names() -> bool {
    use std::sync::OnceLock;
    static FROM_ENV: OnceLock<bool> = OnceLock::new();
    WASM_NAMES.with(|c| c.get()).unwrap_or_else(|| {
        *FROM_ENV.get_or_init(|| std::env::var("VITASLOP_WASM_NAMES").is_ok())
    })
}

/// Emit the guest-address name section on this thread, overriding the knob above. See
/// [`emit_wasm_names`] - the browser has no environment, and the browser is where the
/// profile is taken.
pub fn set_wasm_names(on: bool) {
    WASM_NAMES.with(|c| c.set(Some(on)));
}

/// When `VITASLOP_TRACK_PC` is set, each basic block writes its own guest start
/// address into [`GUEST_PC_GLOBAL`] before executing, so a trap's register dump can
/// report exactly which guest instruction faulted (block granularity - the block is
/// short enough that the fault site is unambiguous once disassembled). A debugging
/// aid with a small runtime cost (one `global.set` per block), so it stays off for
/// shipped builds; the module is byte-identical to a normal build when unset.
fn track_pc() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    TRACK_PC.with(|c| c.get()).unwrap_or_else(|| {
        *CELL.get_or_init(|| std::env::var("VITASLOP_TRACK_PC").is_ok())
    })
}

/// Turn guest-PC tracking on for this thread, overriding the knob above.
///
/// >>> IT IS BROWSER-REACHABLE, AND A BROWSER TRAP IS WHY. The browser reports a fault as a
/// > > > wasm stack plus a register dump, and without this the dump's `pc` reads 0 - so the
/// > > > one thing that would end the disassembly guessing ("WHICH instruction dereferenced
/// > > > the null") is exactly what a browser-only fault cannot say. Emitted at transpile
/// > > > time, in a worker with no environment to read.
pub fn set_track_pc(on: bool) {
    TRACK_PC.with(|c| c.set(Some(on)));
}

/// `VITASLOP_GUEST_PROF`: mark the guest function each SMP worker is executing - see
/// [`abi::SMP_PROF_SLOT_OFFSET`]. Emit-time, so it is set on the transpiling worker; off, the
/// module is byte-for-byte the unprofiled one.
pub fn set_guest_prof(on: bool) {
    GUEST_PROF.with(|c| c.set(on));
}

fn guest_prof() -> bool {
    GUEST_PROF.with(|c| c.get()) && smp()
}

/// One profile mark: this worker's guest-function slot := `addr`. Untolled - bookkeeping the
/// game clock must not be billed for.
fn emit_prof_mark(f: &mut Body, addr: u32) {
    if !guest_prof() {
        return;
    }
    let Some(base) = PROF_PREEMPT_BASE.with(|c| c.get()) else { return };
    // slot = base + 4*OFFSET + 4*STRIDE*w, with w recovered from this instance's preempt pointer
    // (`base + 4*w`). Masked so an instance not yet pointed (the "never" word below the base)
    // still lands inside the mirror block instead of trapping.
    f.untolled(&W::GlobalGet(PREEMPT_GLOBAL));
    f.untolled(&W::I32Const(base as i32));
    f.untolled(&W::I32Sub);
    f.untolled(&W::I32Const(0xff));
    f.untolled(&W::I32And);
    f.untolled(&W::I32Const(abi::SMP_PROF_SLOT_STRIDE.trailing_zeros() as i32));
    f.untolled(&W::I32Shl);
    f.untolled(&W::I32Const(addr as i32));
    f.untolled(&W::I32Store(MemArg { offset: base + 4 * u64::from(abi::SMP_PROF_SLOT_OFFSET), align: 2, memory_index: 0 }));
}

/// Function indices of the host imports (imports occupy the low function-index
/// space, in declaration order).
const SVC_FUNC: u32 = 0;
pub(crate) const IMPORT_FUNC: u32 = 1;
/// Selector tag for a store-watchpoint hit inside an INLINED bulk primitive
/// (`sceClibMemcpy` / `sceClibMemset`). The `svc` trace handler treats any selector with the
/// top bit set as a guest address, and an inlined import has no call site to name, so the
/// import INDEX is tagged into that space instead. `0xB01C0000` is outside every guest image
/// range (the loader pins modules at 0x81000000 and up), so a tagged selector cannot be
/// mistaken for a real function address in a trace line.
const BULK_WATCH_TAG: u32 = 0xB01C_0000;
/// `env.dispatch_miss(target, caller)`: the indirect-call dispatcher calls this
/// when a runtime function-pointer matches no translated function, so an unmapped
/// target becomes a reported, debuggable trap instead of an opaque `unreachable`.
const DISPATCH_MISS_FUNC: u32 = 2;
/// The non-suspending NID trap - see [`abi::IMPORT_FAST_NAME`]. Declared LAST so the three
/// imports above keep the indices every backtrace mapping was written against.
const IMPORT_FAST_FUNC: u32 = 3;
/// Number of imported functions before the guest functions. Re-exported through
/// [`abi::IMPORT_FUNC_COUNT`] so hosts mapping a trap backtrace stay in lockstep.
pub(crate) const IMPORT_FUNCS: u32 = abi::IMPORT_FUNC_COUNT;

/// WASM global index of the diagnostic store-watchpoint "armed" latch, appended
/// after the whole register file (see [`emit_module`]).
const WATCH_ARMED_GLOBAL: u32 = abi::TOTAL_GLOBAL_COUNT;

/// WASM global index of the diagnostic guest-PC tracker, appended just after the
/// watchpoint latch (see [`track_pc`] and [`emit_module`]). Holds the address of
/// the basic block currently executing; on a trap the host reads it back to name
/// the faulting guest instruction.
const GUEST_PC_GLOBAL: u32 = abi::TOTAL_GLOBAL_COUNT + 1;

/// WASM global index of the read-watchpoint match counter, appended after the guest-PC
/// tracker. Counts matching loads so `VITASLOP_WATCH_READ_SKIP` can skip the first N
/// (init/idle) hits and trap on a later one - the way to see a consumer that runs every
/// frame without the trap always landing on the first (startup) read.
const WATCH_READ_COUNT_GLOBAL: u32 = abi::TOTAL_GLOBAL_COUNT + 2;

/// WASM global index of the store-watchpoint match counter (appended after `TP_GLOBAL`).
/// Lets `VITASLOP_WATCH_STORE_SKIP` skip the first N matching stores and trap on a later
/// one - e.g. to catch a map's node-count *decrement* past its earlier increments.
const WATCH_STORE_COUNT_GLOBAL: u32 = abi::TOTAL_GLOBAL_COUNT + 4;

// Software fuel: how many guest loop iterations a thread may run before it must give
// the scheduler a turn. 0 (the default) emits no fuel points at all and the module is
// byte-identical to a build without this feature.
//
// # Why this exists, and why only some hosts want it
// A guest thread can only be taken off the CPU at a point the engine can interrupt.
// Natively that is free: wasmtime's `fuel_async_yield_interval` interrupts a thread
// after a fixed amount of EXECUTION, whatever it is doing. The browser's WebAssembly
// engine has no such counter - there, a guest thread leaves the CPU only when it calls
// out to the host, which is why browser preemption counts HOST CALLS
// (`VITASLOP_BROWSER_QUANTUM_CALLS`).
//
// That covers a busy-wait that polls the host, and it does NOT cover a guest loop that
// makes no host call at all. Such a loop was long assumed not to exist in this title;
// it does. Measured: with host-call preemption alone the browser reached display flip 2
// and then burned 100% CPU indefinitely with a completely FLAT host-call count, while
// native ran the same boot to flip 45 in 4.3 s. The loop spins on a word another thread
// writes, so it can only ever end if something else is allowed to run.
//
// So a host with no engine fuel asks for fuel in the CODE. The counter lives in a wasm
// global (`abi::FUEL_GLOBAL`), which is per-instance - and the preemptive scheduler
// runs one instance per guest thread, so each thread gets its own quantum for free.
//
// # Where the check is emitted, and why that placement is both complete and cheap
// Only on LOOP BACK EDGES: a re-entry of the dispatch loop whose target block address
// is at or below the branching block's. That is complete, because every cycle in a
// control-flow graph contains at least one edge to an address no higher than its
// source - take the lowest-addressed block in the cycle and look at the edge entering
// it. And it is cheap, because straight-line code and forward branches emit nothing;
// only the code that can actually spin pays.
//
// Function entry deliberately gets NO check. An unbounded cycle through CALLS cannot
// spin here: calls are real wasm calls, so a call cycle grows the wasm stack and traps
// rather than running forever.
//
// Thread-local for the same reason as `ARM_WORD_OFF`: emission is single-threaded per
// module, while a test binary emits several modules at once on several threads. A
// process-global here would let one test's fuel setting silently change every other
// test's module.
thread_local! {
    static FUEL_INTERVAL: std::cell::Cell<u32> = const { std::cell::Cell::new(u32::MAX) };
}

/// Set the fuel interval for modules emitted on this thread after this call (0 disables).
/// A host with no engine-level fuel calls this before transpiling; one with real fuel
/// leaves it alone and pays nothing. Overrides `VITASLOP_FUEL`, which is the same knob
/// for a native experiment (the browser has no environment to read one from).
pub fn set_fuel_interval(n: u32) {
    FUEL_INTERVAL.with(|c| c.set(n));
}

/// The fuel interval this build emits with: an explicit [`set_fuel_interval`] if one was
/// made on this thread, else `VITASLOP_FUEL`, else 0 (no fuel). `u32::MAX` is the "never
/// set" sentinel, so a host CAN ask for 0 explicitly and mean it.
pub fn fuel_interval() -> u32 {
    use std::sync::OnceLock;
    static FROM_ENV: OnceLock<u32> = OnceLock::new();
    match FUEL_INTERVAL.with(|c| c.get()) {
        u32::MAX => *FROM_ENV.get_or_init(|| {
            std::env::var("VITASLOP_FUEL").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0)
        }),
        n => n,
    }
}

/// `VITASLOP_FLAG_POISON=0|1` - the FALSIFIER for the flag-liveness pass
/// ([`crate::flags`]). Instead of leaving an elided flag alone, store this constant into
/// it, so a flag the analysis called dead and something then READS carries a value that
/// is wrong rather than merely stale.
///
/// # Why this can be trusted where a code review cannot
/// Dead-flag elimination is the one optimisation here whose mistakes are invisible: the
/// wrong answer is not a crash or a wrong pixel, it is a flag that happens to hold the
/// right value anyway on the run you tried. The ARM conformance corpus checks all four
/// flags but only at a case's END, where every flag is live by construction, so it cannot
/// see a mid-function claim at all.
///
/// # How to run it: TWO poisoned builds against each other, never against the plain one
/// `VITASLOP_FLAG_POISON=0` and `VITASLOP_FLAG_POISON=1` emit the same NUMBER of
/// operators and differ only in one constant. So they burn identical fuel, advance the
/// guest clock identically, and schedule identically - a perfect A/B in which the single
/// variable is the value an elided flag holds. Run the title in both and compare the
/// renders: identical means nothing read a flag the analysis called dead, because a read
/// would have to resolve differently for 0 than for 1. A difference names a bug in the
/// analysis, loudly.
///
/// It takes a VALUE rather than being a plain switch for exactly that reason: a flag holds
/// 0 or 1, so a single poison constant leaves half of all wrong reads accidentally right.
///
/// **Do NOT compare a poisoned build against the ordinary one.** The stores go through
/// [`Body::untolled`], which excludes them from the SOFTWARE fuel counter - and that
/// counter is the browser's. Native has no software fuel; it meters with wasmtime, which
/// bills every operator in the module including these. MEASURED: the same 7450-frame race
/// burns 339,995,880,296 fuel poisoned against 325,596,212,794 plain, so the poisoned run
/// has a different clock and a different thread interleaving and its render legitimately
/// differs. `untolled` means "not OUR fuel", not "free".
///
/// RESULT, 2026-08-15f: both poison arms rendered SHA-256 `50164a52...` at frame 7450 of the
/// committed scripted race, bit-identical, on identical fuel. No elided flag was read.
fn flag_poison() -> Option<i32> {
    use std::sync::OnceLock;
    static CELL: OnceLock<Option<i32>> = OnceLock::new();
    *CELL.get_or_init(|| {
        std::env::var("VITASLOP_FLAG_POISON").ok().and_then(|s| s.trim().parse().ok())
    })
}

/// The A/B arm for [`emit_flags_add`]'s carry and overflow forms: `VITASLOP_FLAGS_WIDE_C=1`
/// emits the 64-bit carry, the complement overflow, and the unconditional carry-in add that
/// were there before, so the two lowerings can be interleaved within one build.
///
/// **It reverts the closed FORMS, not the whole statement.** Both arms keep the
/// `local.tee` that replaced a `local.set`/`local.get` pair on the two operands, because
/// that is two operators and is not what the arm is asking about. An arm that reverts more
/// than the question does not answer it.
///
/// VALUE-sensitive, like every other arm here: a presence-only reading has already cost
/// this project a whole measurement, an arm typed `=0` being the ON build.
pub fn flags_wide_c() -> bool {
    use std::sync::OnceLock;
    static FROM_ENV: OnceLock<bool> = OnceLock::new();
    FLAGS_WIDE_C.with(|c| c.get()).unwrap_or_else(|| {
        *FROM_ENV
            .get_or_init(|| matches!(std::env::var("VITASLOP_FLAGS_WIDE_C").as_deref(), Ok("1")))
    })
}

/// Choose the carry and overflow forms for this thread, overriding the knob above. The
/// browser has no environment, so this is the only way it can ask - and the browser is the
/// engine that has to answer, because the desktop already measured the change at zero.
pub fn set_flags_wide_c(on: bool) {
    FLAGS_WIDE_C.with(|c| c.set(Some(on)));
}

/// The ablation arm that prices a dispatch re-entry: `VITASLOP_DISPATCH_ALL=1` sends even a
/// FALLTHROUGH through the function's `br_table` dispatch loop. See [`emit_term`].
///
/// VALUE-sensitive, like every other arm here.
///
/// >>> IT IS BROWSER-REACHABLE, AND THAT IS THE WHOLE POINT OF IT.
/// > > > What this arm prices - an indirect branch through a `br_table` - is the one cost no
/// > > > operator count and no fuel figure can see, and the DESKTOP has already been shown unable
/// > > > to answer questions of that shape: an 8.7% cut in executed operators moved wasmtime's
/// > > > wall clock by nothing and the browser by 4.5% ([[vitaslop-operator-count-is-not-browser-time]]).
/// > > > V8 is the engine whose branch predictor is being asked about, so the arm has to be
/// > > > selectable where the transpile actually happens - in the browser's throwaway worker,
/// > > > which has no environment to read.
pub fn dispatch_all() -> bool {
    use std::sync::OnceLock;
    static FROM_ENV: OnceLock<bool> = OnceLock::new();
    DISPATCH_ALL.with(|c| c.get()).unwrap_or_else(|| {
        *FROM_ENV.get_or_init(|| matches!(std::env::var("VITASLOP_DISPATCH_ALL").as_deref(), Ok("1")))
    })
}

/// Route even a FALLTHROUGH through the dispatch loop on this thread, overriding the knob
/// above. See [`dispatch_all`] for why the browser needs its own way to ask.
pub fn set_dispatch_all(on: bool) {
    DISPATCH_ALL.with(|c| c.set(Some(on)));
}

/// Store the poison value into `flag`, if this build is a falsifier build. Untolled, so
/// it is invisible to the fuel counter and therefore to the clock. See [`flag_poison`].
fn poison_flag(f: &mut Body, flag: abi::Flag) {
    if let Some(v) = flag_poison() {
        f.untolled(&W::I32Const(v));
        f.untolled(&W::GlobalSet(abi::flag_global(flag)));
    }
}

/// Emit a fuel point: decrement this thread's quantum and, when it runs out, hand the
/// scheduler a turn. A no-op unless the build opted into fuel, so an ordinary module is
/// byte-identical.
///
/// The reload lives in the emitted code rather than in the host because the guest stack
/// resumes exactly where it suspended: a host that forgot to refill would re-yield on
/// the very next back edge, turning a preemption into a livelock of its own. `i32.le_s`
/// rather than `i32.eqz` for the same reason - a counter that somehow went negative must
/// still preempt, not run forever undetected.
/// Test the fuel counter and, when it has run out, hand the scheduler a turn. Emitted on
/// LOOP BACK EDGES only; a no-op unless the build opted into fuel, so an ordinary module
/// is byte-identical.
///
/// # The unit is wasmtime's fuel, because that is what native's quantum is measured in
/// The counter drives the browser's virtual game clock (a preemption charges
/// `charge_cpu_quantum`), so it has to measure guest EXECUTION the way native's engine
/// fuel does. It now does so by construction: [`Body`] reproduces wasmtime's own
/// accounting - its operator cost table and its flush points - so the browser's quantum
/// and native's `fuel_async_yield_interval` are the same number of the same thing rather
/// than two scales that have to be fitted to each other.
///
/// Four cheaper models were measured against native's clock curve on the same title and
/// input, and every one of them is wrong in a way no constant can absorb:
///
/// | model                            | ~f10,300 | ~f29,300 | ~f40,800 |
/// |----------------------------------|----------|----------|----------|
/// | flat 1 per back edge             | -1.6%    | -5.0%    | -15.4%   |
/// | the back-edge block's IR size    | -11.1%   | -5.8%    | -14.6%   |
/// | every block's IR size, up front  | -12%     | -12%     | -12%     |
/// | every block's wasm size, up front| about 3.4x FAST                |
///
/// Each failure named the next mistake. Weighting the back-edge block alone changed
/// nothing, because a loop body is usually SEVERAL blocks and only the one carrying the
/// edge was charged. Charging every block fixed that but left a uniform 12%, because an
/// IR statement is a PROXY for a wasm instruction whose ratio varies by screen. Counting
/// wasm instructions instead overshot by 3.4x, for two reasons that only the real
/// algorithm settles: wasmtime bills NOTHING for `end`/`block`/`loop`/`return`/`drop`,
/// which are a large share of this codegen, and it bills only the operators actually
/// EXECUTED, where an up-front block charge bills every untaken `if` arm as well.
///
/// The BRANCH stays on back edges only. Straight-line code cannot spin, so only the code
/// that can actually livelock pays for the test.
fn emit_fuel_check(f: &mut Body) {
    let n = fuel_interval();
    if n == 0 {
        return;
    }
    // Commit anything still buffered first: the test must see what this thread has just
    // done, not what it had done one basic block ago.
    f.flush();
    // AFTER the flush, which charges itself: the two spans would otherwise both land in
    // `unbilled_work` and the commit would be counted twice.
    let mark = f.unbilled_mark();
    // The counter is ADVANCED by `Body`'s own accounting; this only tests it. Advancing
    // here as well would double-charge the block carrying the back edge.
    //
    // The operator half is the LOW 32 bits of `WORK_GLOBAL`, so the test masks it out and
    // compares it against the interval. It counts UP (both halves do, so the packed commit
    // needs no borrow), hence `ge_u` against the interval rather than the old `le_s`
    // against zero. `ge_u` also keeps the "a counter that somehow overshot must still
    // preempt" property the signed test had.
    f.untolled(&W::GlobalGet(abi::WORK_GLOBAL));
    f.untolled(&W::I64Const(abi::WORK_OPS_MASK));
    f.untolled(&W::I64And);
    f.untolled(&W::I64Const(i64::from(n)));
    f.untolled(&W::I64GeU);
    if smp() {
        // ...OR another worker asked this one for its CPU back - see `PREEMPT_GLOBAL`. A plain
        // load: the word only ever goes 0 -> 1 behind this thread's back, and seeing the 1 a
        // few iterations late costs a few iterations.
        f.untolled(&W::GlobalGet(PREEMPT_GLOBAL));
        f.untolled(&W::I32Load(MemArg { offset: 0, align: 2, memory_index: 0 }));
        f.untolled(&W::I32Const(0));
        f.untolled(&W::I32Ne);
        f.untolled(&W::I32Or);
    }
    f.untolled(&W::If(BlockType::Empty));
    f.untolled(&W::I32Const(abi::FUEL_SELECTOR as i32));
    f.untolled(&W::Call(IMPORT_FUNC));
    // Clear the OPERATOR half and keep the instruction half: the quantum restarts, the
    // guest's retired-instruction total does not. Zeroing the whole global here would
    // reset the clock's counter every quantum and the game clock would never advance.
    f.untolled(&W::GlobalGet(abi::WORK_GLOBAL));
    f.untolled(&W::I64Const(!abi::WORK_OPS_MASK));
    f.untolled(&W::I64And);
    f.untolled(&W::GlobalSet(abi::WORK_GLOBAL));
    f.untolled(&W::End);
    f.charge_unbilled_work(mark);
}

/// Number of matching store-watchpoint hits to skip before trapping (`VITASLOP_WATCH_
/// STORE_SKIP`, default 0 = trap on the first).
fn watch_store_skip() -> u32 {
    use std::sync::OnceLock;
    static CELL: OnceLock<u32> = OnceLock::new();
    *CELL.get_or_init(|| {
        emit_var("VITASLOP_WATCH_STORE_SKIP")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// Number of matching read-watchpoint hits to skip before trapping (`VITASLOP_WATCH_
/// READ_SKIP`, default 0 = trap on the first). Lets the trap land past startup reads.
fn watch_read_skip() -> u32 {
    use std::sync::OnceLock;
    static CELL: OnceLock<u32> = OnceLock::new();
    *CELL.get_or_init(|| {
        emit_var("VITASLOP_WATCH_READ_SKIP")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// Optional guest-PC EXCLUDE window for the read watchpoint (`VITASLOP_WATCH_READ_
/// PC_EXCL=<lo>-<hi>` hex): when set, a match only traps if the currently-executing
/// block's guest address (from `VITASLOP_TRACK_PC`) is OUTSIDE `[lo, hi)`. This peels
/// one consumer of a hot field apart from others - e.g. a menu/dialog read of an input
/// field that a per-frame input *system* (a known address window) also reads, which
/// would otherwise always trap first. Requires `VITASLOP_TRACK_PC`.
fn watch_read_pc_exclude() -> Option<(u32, u32)> {
    use std::sync::OnceLock;
    static CELL: OnceLock<Option<(u32, u32)>> = OnceLock::new();
    *CELL.get_or_init(|| {
        let s = std::env::var("VITASLOP_WATCH_READ_PC_EXCL").ok()?;
        let (lo, hi) = s.trim().split_once('-')?;
        let lo = u32::from_str_radix(lo.trim().trim_start_matches("0x"), 16).ok()?;
        let hi = u32::from_str_radix(hi.trim().trim_start_matches("0x"), 16).ok()?;
        Some((lo, hi))
    })
}

/// Diagnostic callee-saved-register guard. When `VITASLOP_GUARD_REG=<n>` (a single
/// ARM register number, e.g. `7`) is set at transpile time, the value of that register
/// is snapshotted into a scratch local immediately before every direct `Call` and
/// indirect `blx`/`bx`, and compared against the register right after the call returns;
/// a mismatch traps (`unreachable`) so the first callee that fails to preserve a
/// callee-saved register (a mislifted push/pop or LDM/STM, or a wrong indirect
/// dispatch) is pinpointed. Pair with `VITASLOP_TRACK_PC` + `VITASLOP_WASM_NAMES`: the
/// trap's `guest_block` names the call site and the backtrace names the caller, so the
/// call target in that block is the culprit. Zero cost and byte-identical when unset.
fn guard_reg() -> Option<u8> {
    use std::sync::OnceLock;
    static CELL: OnceLock<Option<u8>> = OnceLock::new();
    *CELL.get_or_init(|| {
        std::env::var("VITASLOP_GUARD_REG")
            .ok()
            .and_then(|s| s.trim().parse::<u8>().ok())
            .filter(|&r| (r as usize) < 15)
    })
}

/// Diagnostic guest-function entry tracer. When `VITASLOP_TRACE_FUNCS=<hex>[,<hex>...]`
/// is set at transpile time, each listed guest function emits `svc #<its own address>`
/// as its first instruction, so the host `svc` handler logs the entry (address + the
/// incoming argument registers) before the body runs. Guest `svc` immediates are 24-bit,
/// so an immediate with the top bit set (a guest address, always >= 0x81000000) is
/// unambiguously a trace marker, never a real syscall. Zero cost and byte-identical when
/// unset. Pairs with `VITASLOP_WASM_NAMES` to name the call chain.
fn trace_funcs() -> &'static std::collections::BTreeSet<u32> {
    use std::sync::OnceLock;
    static CELL: OnceLock<std::collections::BTreeSet<u32>> = OnceLock::new();
    CELL.get_or_init(|| {
        std::env::var("VITASLOP_TRACE_FUNCS")
            .ok()
            .map(|s| {
                s.split(',')
                    .filter_map(|t| {
                        u32::from_str_radix(t.trim().trim_start_matches("0x"), 16).ok()
                    })
                    .collect()
            })
            .unwrap_or_default()
    })
}

/// Diagnostic indirect-call tracer. `VITASLOP_TRACE_INDIRECT=<lo>-<hi>` (hex, inclusive)
/// makes the module dispatcher log every indirect (`blx`/`bx`) call whose resolved target
/// lands in `[lo, hi]`, by routing the target through the `svc` handler (which prints the
/// target address plus the live argument registers r0..r3 and lr = the caller's return).
/// This reveals the runtime vtable dispatch graph that static call-graph analysis cannot
/// follow. Zero cost / byte-identical when unset.
///
/// Honours [`arm_at_frame`], which is what makes it usable on a live title: a virtual call
/// in an engine's refcount or resource path runs millions of times during boot, so an
/// ungated trace of one is gigabytes of the wrong window. Gated, the same knob answers "who
/// called addRef/release on this object, in the 60 frames around the trap".
fn trace_indirect_range() -> Option<(u32, u32)> {
    use std::sync::OnceLock;
    static CELL: OnceLock<Option<(u32, u32)>> = OnceLock::new();
    *CELL.get_or_init(|| {
        let s = std::env::var("VITASLOP_TRACE_INDIRECT").ok()?;
        let (lo, hi) = s.split_once('-')?;
        let lo = u32::from_str_radix(lo.trim().trim_start_matches("0x"), 16).ok()?;
        let hi = u32::from_str_radix(hi.trim().trim_start_matches("0x"), 16).ok()?;
        Some((lo, hi))
    })
}

/// Diagnostic per-basic-block execution tracer. `VITASLOP_TRACE_BLOCKS=<lo>-<hi>` (hex,
/// inclusive) makes every basic block whose guest start address lands in `[lo, hi]` emit
/// `svc #<block address>` as its first instruction, so the host `svc` handler logs the
/// block entry (address + live registers r0..r3, r8, lr) in execution order. This is the
/// ground-truth "which path did the function actually take" trace: run it over a single
/// function's address span and compare the observed block sequence to the static CFG to
/// find where a mis-lifted branch/computation steers control the wrong way. Zero cost /
/// byte-identical when unset.
///
/// SEVERAL ranges may be given, comma-separated (`<lo>-<hi>,<lo>-<hi>`). A producer and
/// the consumer that later trips over its result are rarely adjacent in the image, and
/// one range per run cannot interleave them - which is the whole question when two
/// threads disagree about whether a resource still exists.
///
/// A malformed range is a hard error rather than a silently dropped one: a typo that
/// quietly traces nothing is indistinguishable from "the code never ran", which is
/// exactly the reading this instrument exists to settle.
fn trace_blocks_ranges() -> Vec<(u32, u32)> {
    use std::sync::OnceLock;
    if let Some(r) = TRACE_BLOCKS.with(|c| c.borrow().clone()) {
        return r;
    }
    static CELL: OnceLock<Vec<(u32, u32)>> = OnceLock::new();
    CELL.get_or_init(|| {
        let Ok(s) = std::env::var("VITASLOP_TRACE_BLOCKS") else {
            return Vec::new();
        };
        let r = parse_trace_blocks(&s);
        // SAY THAT IT ARMED, on this path too. The browser's wiring has announced it since it
        // was written; the native one read the environment straight and said nothing, so a run
        // whose ranges covered no block looked exactly like a run whose hooks never fired -
        // and the companion knobs (`VITASLOP_REGTRACE`, `VITASLOP_SNAPSHOT`) then produce no
        // file, which reads as "the code never ran" rather than "nothing was instrumented".
        // Every other watchpoint in this file says it armed for exactly this reason.
        eprintln!(
            "trace blocks: ARMED over {} range(s) {} - every BLOCK ENTRY inside them calls the \
             svc hook. A run with no hook output means no block STARTED in these ranges; it \
             does not mean the code did not run, because a range landing mid-block instruments \
             nothing.",
            r.len(),
            r.iter().map(|(a, b)| format!("{a:#x}-{b:#x}")).collect::<Vec<_>>().join(", ")
        );
        r
    })
    .clone()
}

/// Parse the `<lo>-<hi>[,<lo>-<hi>]` range list the block tracer takes, shared by the
/// environment reader above and [`set_trace_blocks`] so the browser cannot be handed a
/// spelling the desktop would reject.
pub fn parse_trace_blocks(s: &str) -> Vec<(u32, u32)> {
    {
        s.split(',')
            .filter(|t| !t.trim().is_empty())
            .map(|t| {
                let parse = |v: &str| u32::from_str_radix(v.trim().trim_start_matches("0x"), 16);
                let (lo, hi) = t.split_once('-').unwrap_or_else(|| {
                    panic!("VITASLOP_TRACE_BLOCKS: {t:?} is not <lo>-<hi> (hex)")
                });
                match (parse(lo), parse(hi)) {
                    (Ok(lo), Ok(hi)) if lo <= hi => (lo, hi),
                    _ => panic!("VITASLOP_TRACE_BLOCKS: {t:?} is not a valid hex range <lo>-<hi>"),
                }
            })
            .collect()
    }
}

/// Select the block-trace ranges for this thread, overriding the knob above.
///
/// >>> IT IS BROWSER-REACHABLE, AND THAT IS THE POINT. The trace is emitted at TRANSPILE
/// > > > time, and in the browser the transpile happens in a throwaway worker with no
/// > > > environment to read. Without this seam the one instrument that answers "which path
/// > > > did this function actually take" existed only on the desktop - and the divergences
/// > > > worth chasing are precisely the ones where the desktop is the arm that WORKS.
pub fn set_trace_blocks(ranges: Vec<(u32, u32)>) {
    TRACE_BLOCKS.with(|c| *c.borrow_mut() = Some(ranges));
}

/// Diagnostic forced return. `VITASLOP_FORCE_RET=<hex addr>:<dec value>[,...]` makes each
/// listed guest function immediately `return value` (value left in the r0 global) as its
/// first action, skipping its body. This tests downstream causality: force a readiness /
/// predicate function to a fixed result and observe how far the boot then progresses,
/// without needing to find and fix its real producer first. Zero cost / byte-identical when
/// unset. Pairs with `VITASLOP_TRACE_FUNCS` to confirm the forced function actually runs.
fn force_ret() -> &'static std::collections::BTreeMap<u32, u32> {
    use std::sync::OnceLock;
    static CELL: OnceLock<std::collections::BTreeMap<u32, u32>> = OnceLock::new();
    CELL.get_or_init(|| {
        std::env::var("VITASLOP_FORCE_RET")
            .ok()
            .map(|s| {
                s.split(',')
                    .filter_map(|t| {
                        let (a, v) = t.trim().split_once(':')?;
                        let addr = u32::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()?;
                        let val: u32 = v.trim().parse().ok()?;
                        Some((addr, val))
                    })
                    .collect()
            })
            .unwrap_or_default()
    })
}

/// When `VITASLOP_TRAP_HALT` is set, a `Term::Halt` (a block that ran off the end of decoded
/// code, i.e. an undecoded-op cutoff) traps instead of returning, so the first such cutoff
/// actually reached at runtime faults loudly instead of silently returning an incomplete
/// function. A debugging aid to drive the decode-gap grind along the real boot path.
fn trap_halt() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| std::env::var("VITASLOP_TRAP_HALT").is_ok())
}

/// Scratch local holding the pre-call snapshot of the guarded register (see
/// [`guard_reg`]). Only declared when the guard is enabled, so an unguarded build is
/// byte-identical; it follows the v128 scratch locals and the low-bank NEON cache.
const L_GUARD: u32 = L_NQ0 + NQ_COUNT;

/// Store-watchpoint mode, from `VITASLOP_WATCH_STORE_MODE` (default `any`):
/// `any` traps on any store to the address, `nz` only on a non-zero store, `arm`
/// arms on a non-zero store and traps on a later zero store (catches a field that
/// is set correctly then wrongly cleared).
fn watch_store_arm_mode() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| emit_var("VITASLOP_WATCH_STORE_ARM").is_ok())
}

/// `VITASLOP_WATCH_STORE_LOG` - LOG each store to the watched address (the storing
/// function's address plus the live register file, through the `svc` trace path) and
/// carry on, instead of trapping on the (skip+1)-th.
///
/// The trapping form answers "who wrote this" one writer at a time: each additional
/// writer costs another whole run with `VITASLOP_WATCH_STORE_SKIP` bumped, and it can
/// never say how many writers there are in total - the run just stops trapping, which
/// is indistinguishable from having mis-set the skip. Logging enumerates the complete
/// write history in ONE run, which is what a refcount question needs: "how many times
/// was this incremented, by whom, before the decrement that freed it" is a question
/// about the whole sequence, not about any single writer.
///
/// Pairs with [`arm_at_frame`] (the address of a heap object only exists late) and with
/// `VITASLOP_WATCH_STORE_NZ`.
fn watch_store_log() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| emit_var("VITASLOP_WATCH_STORE_LOG").is_ok())
}

// Scratch locals used by flag computation. Local 0 is `$bb`.
const L_BB: u32 = 0;
const L_T0: u32 = 1;
const L_T1: u32 = 2;
const L_T2: u32 = 3;
/// Fourth i32 scratch: the carry-in of add/sub-family flag computation (an
/// immediate, or the C flag for adc/sbc).
const L_T3: u32 = 4;
/// The four APSR `GE` bits (bits [3:0]) that a byte-wise parallel add/sub
/// (`uadd8`, any modulo [`Stmt::Parallel`]) deposits and a later `sel` reads. A dedicated local, not one of the
/// `L_T*` scratches, because `sel` can be several instructions after the
/// `uadd8` and the scratches are clobbered in between (the byte-search loop in
/// `strlen` interleaves loads).
const L_GE: u32 = 5;
/// The rebased address of a store, held across the guest-store dirty mark
/// ([`emit_dirty_mark`]) so the mark can index the map and still hand the address to
/// the store. Its own local, not one of the `L_T*` scratches, because a store's
/// address is on the stack at points where those are live (the watchpoint path parks
/// the address in `L_T0` and the value in `L_T1`).
///
/// Declared even in a build with tracking off, where nothing reads it: a wasm local is
/// inert and the engine drops it, and making the declaration conditional would make
/// every index after it depend on a knob.
const L_DIRTY: u32 = 6;
/// The decremented vblank-spin budget, held between the store that writes it back and the
/// test that reads it ([`crate::InlineOp::LoadMirrorParking`]). Its own local rather than
/// one of the `L_T*` scratches for the same reason [`L_DIRTY`] is: those are live inside a
/// single instruction's lowering, and nothing here should have to reason about which
/// instruction an inlined import happens to sit next to.
const L_PARK: u32 = 7;
/// The rebased DESTINATION address of one slot inside a per-slot state copy
/// ([`crate::BindStateLayout::copy_slot_stride`]), held so the store watchpoint can be tested
/// against the slot actually being written rather than against the whole array. Its own local
/// for the same reason [`L_DIRTY`] and [`L_PARK`] are: the `L_T*` scratches are live inside a
/// single instruction's lowering, and the copy loop's other three are all already spoken for
/// (context, state struct, arrays block).
const L_SLOT: u32 = 8;
/// The operand and carry-out a [`Stmt::Shifter`] computed, read back as [`Value::ShifterOut`]
/// and [`Value::ShifterCarry`] by the instruction that follows it. Their own locals because
/// that instruction's lowering uses the `L_T*` scratches for its own flags.
const L_SHV: u32 = 9;
const L_SHC: u32 = 10;
const L_I32_COUNT: u32 = 11;
/// i64 scratch, used to split/merge a double register across its two aliased
/// single-register halves. Index follows the i32 locals.
const L_D64: u32 = L_I32_COUNT;
/// Two `v128` scratch locals, used by NEON emission to hold a quad register for
/// read-modify-write (writing one D lane of an upper-bank quad) and to stage the
/// two operands of the ops that read each twice (`vabd`/`vabdl`). Follow the i64
/// scratch.
const L_V128A: u32 = L_D64 + 1;
const L_V128B: u32 = L_D64 + 2;
/// A third `v128` scratch, used by the two-register permutes (`vtrn`/`vzip`/`vuzp`) to stash the
/// first result register while the second is computed and written (a plain low-bank `neon_set`
/// itself reuses `L_V128A`, so the staged result must live elsewhere).
const L_V128C: u32 = L_D64 + 3;
/// >>> THE LOW NEON BANK, HELD IN `v128` LOCALS ACROSS A RUN OF VECTOR STATEMENTS.
///
/// Eight `v128` locals, one per low-bank quad Q0..Q7, following the scratch locals. See
/// [`NqState`] and [`nq_load`] for the cache they back: the low bank is stored as 32 scalar
/// `s` globals (the host has to marshal them, and JS cannot touch a `v128` global), so a
/// vector operand there cost a GATHER of four globals and a result a SCATTER of four - and
/// the hottest guest function in a retail racer's race is a straight-line NEON kernel that
/// lives almost entirely in Q0..Q7.
const L_NQ0: u32 = L_V128C + 1;
/// How many low-bank quads there are (Q0..Q7), and therefore how many cache locals.
const NQ_COUNT: u32 = crate::abi::VFP_Q_HI_FIRST as u32;

/// The exported linear-memory layout, returned by [`emit_module`] so the host can
/// provision a shared memory that exactly matches what the module declares.
pub struct EmitOutput {
    /// The emitted WASM module bytes.
    pub wasm: Vec<u8>,
    /// Total linear-memory pages the module declares: the guest region plus the
    /// dispatch address table appended above it (see [`emit_module`]). A host that
    /// *imports* the memory (the preemptive scheduler) must create it with exactly
    /// this many pages; a host that lets the module define its own memory ignores
    /// this (the module already carries the right size).
    pub mem_pages: u32,
    /// Linear-memory byte offset of the "diagnostics armed" word, when this build
    /// was emitted with `VITASLOP_ARM_AT_FRAME` (see [`arm_at_frame`]). The host
    /// writes 1 there once the run reaches the armed frame; until then every
    /// trapping diagnostic is inert. `None` in an ordinary build.
    pub arm_word_off: Option<u64>,
    /// Linear-memory byte offset of the host-mirror block, when some inline import
    /// reads it ([`crate::InlineOp::LoadMirror`]). `None` when none does, which
    /// leaves the memory layout exactly as it was.
    pub mirror_off: Option<u64>,
    /// Linear-memory byte offset of the GUEST-STORE DIRTY MAP, when this build was
    /// emitted with store tracking on ([`dirty_tracking`]). One byte per 4 KB page of
    /// the whole linear memory, set to 1 by every translated store. `None` in a build
    /// without it, which leaves the memory layout exactly as it was.
    ///
    /// See [`emit_dirty_mark`] for what the guest writes and why, and
    /// `TextureSnapshots` in the runtime for what reads it.
    pub dirty_off: Option<u64>,
    /// Layout offset of the runtime entry table - see [`RUNTIME_ENTRY_PAIRS`].
    pub runtime_off: u64,
    /// How many wasm operators this module emits per GUEST INSTRUCTION - see
    /// [`Expansion`].
    pub expansion: Expansion,
}

/// The module's CODE EXPANSION: guest instructions lifted, and wasm operators emitted for
/// them.
///
/// # Why a host needs this number
/// The emulator's game clock is charged per unit of engine FUEL, and a unit of fuel is one
/// executed wasm operator. So the emulated Vita's CPU SPEED is
/// `fuel_rate / expansion` - and `expansion` is a property of this transpiler's codegen,
/// not of the device. Improve the codegen and the emulated console silently gets faster,
/// which is a faithfulness change nobody asked for and nothing reports.
///
/// Until now that factor was a guess written into a doc comment on the calibration
/// constant ("order 0.2-0.5 M ARM instructions"). This measures it. It is STATIC - every
/// emitted operator counted once, not weighted by how often it runs - so it is a property
/// of the build rather than of a run, which is exactly what makes it comparable between
/// two builds.
///
/// The executed figure, which is what the clock actually rides on, is the `fuel ... /frame`
/// line a run reports; compare the two builds' ratio of THAT when a run is available.
#[derive(Clone, Copy, Debug, Default)]
pub struct Expansion {
    /// Guest ARM/Thumb instructions lifted into emitted functions.
    pub arm_instructions: u64,
    /// Wasm operators emitted for them, counted by the same cost rule the fuel counter
    /// uses, so this is directly comparable with a run's fuel figures.
    pub emitted_ops: u64,
    /// Of those, how many are a `global.get`/`global.set` of the ARM CORE STATE - the 16
    /// registers and the four flags.
    ///
    /// This is the share of the translated code that exists only to move guest state
    /// between the instance's globals and the operand stack. In both V8 and Cranelift a
    /// mutable global is a load/store against the instance rather than a machine register,
    /// so it is a memory access per guest operand. It is broken out because it is the
    /// candidate for the next large codegen change (promoting a function's registers into
    /// wasm LOCALS, which the engine can register-allocate), and a change that size wants
    /// its ceiling measured before it is attempted rather than after.
    pub core_state_ops: u64,
    /// Operators the module executes that the work counter does NOT bill: its own commits,
    /// the fuel check, and the register cache's traffic. Zero on a build with no counter.
    ///
    /// # Why this is worth reporting
    /// The counter is meant to reproduce a real engine's accounting, and it is checked
    /// against one (`threaded::software_fuel_report`). But it deliberately excludes its own
    /// bookkeeping, so the two can only agree to within THIS share - and without the share
    /// stated, the resulting ratio looks like a counter that is wrong by a fifth. It is
    /// not; it is a counter that bills GUEST work and nothing else.
    pub unbilled_ops: u64,
    /// `unbilled_ops` SPLIT BY MECHANISM - the work counter's commits and fuel checks, the
    /// guest-store dirty map, and (by subtraction) the promotion cache. See
    /// [`Body::unbilled_work`]. Without the split the total names no fix: three unrelated
    /// mechanisms share it and each has its own ceiling.
    pub unbilled_work_ops: u64,
    pub unbilled_dirty_ops: u64,
    /// Dirty-map marks EMITTED and marks ELIDED because a neighbour's mark in the same
    /// straight-line run already covers them ([`plan_dirty_run`]). The elision is the only
    /// number that prices that change on its own: the operator totals move for half a
    /// dozen unrelated reasons and none of them name this one.
    pub dirty_marks: u64,
    pub dirty_marks_elided: u64,
    /// Store sites addressed off SP (r13), of the sites this analysis can place at all.
    /// Reported so the REJECTED alternative - skip the mark entirely on a stack-relative
    /// store - has a measured share attached to it rather than an assumption.
    pub dirty_sp_stores: u64,
    /// How many work-counter COMMITS the module emits. Divided by `arm_instructions` this
    /// is commits per guest instruction, which is what says whether the flush POLICY is
    /// the cost rather than the four-operator commit itself.
    pub work_flushes: u64,
    /// `(operators, statements)` per lowering category, indexed by [`StmtKind`] - so
    /// "which guest lowering is expensive" has an answer. A 9.88 average over a corpus
    /// holding both `mov r0, r1` and a 64-bit multiply describes neither.
    pub by_stmt: [(u64, u64); StmtKind::COUNT],
    /// `FlagsAdd` sites by live-flag mask (index = the `NZCV` bitset), and how many have a
    /// compile-time carry-in. See [`Body::flags_add_live`].
    pub flags_add_live: [u64; 16],
    pub flags_add_const_cin: u64,
    /// >>> THE SHAPE OF THE EMITTED CONTROL FLOW, which no operator count describes.
    ///
    /// A guest function is one wasm function whose body is a `br_table` dispatch loop over
    /// its basic blocks. Only a `Fallthrough` reaches its successor as straight-line code;
    /// EVERY other transfer - jump, taken conditional, switch arm - sets `$bb` and re-enters
    /// that loop, which is an INDIRECT BRANCH through a jump table. Operators do not price
    /// an indirect branch and neither does fuel, so this is counted separately: `blocks`,
    /// how many of them end in a fallthrough, and how many dispatch re-entries the module
    /// contains. Guest instructions per re-entry is the number that says whether the
    /// dispatch is on the hot path at all.
    pub blocks: u64,
    pub fallthrough_blocks: u64,
    pub dispatch_reentries: u64,
    /// Multi-block functions emitted as structured control flow (`structured`), and those
    /// that kept the dispatch loop (an irreducible graph, a very deep dominator tree, or
    /// `VITASLOP_STRUCTURED_CF=0`). `dispatch_reentries` counts only the latter's.
    pub structured_funcs: u64,
    pub dispatch_funcs: u64,
    /// The low-bank NEON cache's static tally (see [`NqState`]): quads gathered from their
    /// globals, quads written back, and operand accesses served from a local without
    /// either. `hits` against `gathers + writebacks` is the ratio that says whether the
    /// runs are long enough to pay - one gather and one write-back replace a gather per
    /// read and a scatter per write.
    pub neon_cache_gathers: u64,
    pub neon_cache_writebacks: u64,
    pub neon_cache_hits: u64,
    /// What that change would actually be worth, modelled over this same operator stream
    /// under the policy it would have to use. `core_state_ops` is a CEILING and a
    /// misleading one - most of those accesses sit in runs too short to pay a promotion
    /// back. See [`crate::promote`].
    pub promotion: crate::promote::PromotionModel,
}

impl Expansion {
    /// Wasm operators per guest instruction, or 0.0 when nothing was lifted.
    pub fn per_instruction(&self) -> f64 {
        if self.arm_instructions == 0 {
            return 0.0;
        }
        self.emitted_ops as f64 / self.arm_instructions as f64
    }

    /// Share of the module's executed operators that the work counter does not bill, as a
    /// percentage - the amount by which a real engine's metering must read HIGH against
    /// ours over the same code. See [`Self::unbilled_ops`].
    pub fn unbilled_share(&self) -> f64 {
        let total = self.emitted_ops + self.unbilled_ops;
        if total == 0 {
            return 0.0;
        }
        100.0 * self.unbilled_ops as f64 / total as f64
    }

    /// Share of emitted operators that are core-state moves, as a percentage.
    pub fn core_state_share(&self) -> f64 {
        if self.emitted_ops == 0 {
            return 0.0;
        }
        100.0 * self.core_state_ops as f64 / self.emitted_ops as f64
    }
}

/// Host-mirror slots per page. The block is one page, which is far more than the
/// handful of system values that can ever qualify (a value only belongs here if it
/// cannot change while guest code runs), so overflowing it means the rule was
/// abandoned rather than that the block wants growing.
const MIRROR_SLOTS_PER_PAGE: u32 = abi::PAGE_SIZE / 4;

/// The host-mirror slot holding the EXCLUSIVE MONITOR's recorded address.
///
/// Must equal `vitaslop_runtime::vita::mirror::SLOT_EXCL`: the host clears that slot before
/// every resume and the emitted `LDREX`/`STREX` read and write it. The two crates do not
/// share a header, so the agreement is asserted by
/// `the_exclusive_monitor_slot_matches_the_host` in the runtime's mirror tests.
const EXCL_SLOT: u32 = 9;

// Linear-memory byte offset of the exclusive-monitor word, set by the layout pass. Zero only
// in a build with no mirror block, which cannot happen - the block is now unconditional
// precisely so `LDREX` always has somewhere to record.
thread_local! {
    static EXCL_OFF: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Layout offset of the SMP monitor version table ([`abi::SMP_EXCL_VER_SLOT`]).
    static EXCL_VER_OFF: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

// >>> SMP CODEGEN, and the SHARED host memory it needs. Both thread-local for the reason
// `FUEL_INTERVAL` is: emission is per thread, and a test binary emits several modules at
// once on several threads.
//
// `SHARED_HOST_MEMORY` is a property of the HOST BUNDLE, not of the run: a host built with
// wasm threads has a `shared` linear memory, and an import of it must say `shared` (and give a
// maximum) or instantiation fails. It changes nothing the guest can observe.
//
// `SMP` is the run's choice (`VITASLOP_SMP=1`): several guest threads execute AT ONCE on
// several workers over one memory. That makes three things this emitter otherwise assumes
// untrue - a monitor in one shared word, a barrier that does nothing, and a dirty-mark run
// whose epoch cannot move underneath it - and each is emitted differently under it. Off, the
// module is byte-for-byte what it was.
thread_local! {
    static SHARED_HOST_MEMORY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SMP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FUNCTION_EXPORTS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Whether modules emitted on this thread export EVERY translated function by name
/// ([`abi::func_export`]). On by default, and native keeps it: wasmtime resolves an export
/// when it is asked for one, so the list costs nothing there.
///
/// # >>> WHY THE BROWSER TURNS IT OFF: V8 MATERIALISES EVERY EXPORT, PER INSTANCE
/// Building an instance's `exports` object gives every exported function its JS wrapper -
/// a `JSFunction`, a `SharedFunctionInfo`, `WasmExportedFunctionData`, `WasmInternalFunction`,
/// a `WasmFuncRef` and its name string - and each of those holds entries in V8's pointer
/// tables, which are FINITE and shared by the whole renderer process. The browser gives
/// every guest thread its own instance. MEASURED (an arcade fighter, `v8.gc_stats` trace):
/// 42,746 exports x 67 instances = 2,864,025 live wrappers in the first 11 s of a run, with
/// nothing ever reading more than a handful of them; the renderer then died at
/// `V8 process OOM (ExternalEntityTable::AllocateEntry)` once ordinary churn used up what
/// was left - every run, 1.15-1.37 M thread switches in, on Chrome 147 and 153, one worker
/// or four. Off, the host enters guest code through [`abi::DISPATCH_EXPORT`] instead.
pub fn set_function_exports(on: bool) {
    FUNCTION_EXPORTS.with(|c| c.set(on));
}

/// Whether modules emitted on this thread carry the per-function exports - see
/// [`set_function_exports`].
pub fn function_exports() -> bool {
    FUNCTION_EXPORTS.with(|c| c.get())
}

/// Declare that the host memory a `host_off` module imports is a SHARED memory (a wasm
/// threads build). See [`SHARED_HOST_MEMORY`].
pub fn set_shared_host_memory(on: bool) {
    SHARED_HOST_MEMORY.with(|c| c.set(on));
}

/// Emit modules on this thread for PARALLEL guest execution. See [`SMP`]. Implies nothing
/// about the memory's sharedness - that is [`set_shared_host_memory`] - but is useless
/// without it, so [`emit_module`] refuses the combination.
pub fn set_smp(on: bool) {
    SMP.with(|c| c.set(on));
}

/// Whether modules emitted on this thread are SMP builds - see [`set_smp`].
pub fn smp() -> bool {
    SMP.with(|c| c.get())
}

fn shared_host_memory() -> bool {
    SHARED_HOST_MEMORY.with(|c| c.get())
}

/// The largest memory a wasm32 shared import may be given: 4 GiB. The host declares its own
/// maximum (the threads bundle links with `--max-memory=4294967296`), and an import's maximum
/// must be at least the provided memory's, so the import states the architectural ceiling.
const SHARED_MEMORY_MAX_PAGES: u64 = 65_536;

/// >>> THE PER-INSTANCE EXCLUSIVE MONITOR of an SMP build: three globals appended after the
/// work counter (so no existing index moves), present ONLY in an SMP module.
///
/// `EXCL_ADDR` is the guest address the last `LDREX` armed (0 = none), `EXCL_VAL` the 32-bit
/// value it read, `EXCL_VAL64` the doubleword `LDREXD` read. Per instance = per guest thread,
/// which is what the ARM LOCAL monitor is; the one shared mirror word the non-SMP build uses
/// would let one worker's `LDREX` arm or spend another's.
const EXCL_ADDR_GLOBAL: u32 = abi::WORK_GLOBAL + 1;
const EXCL_VAL_GLOBAL: u32 = abi::WORK_GLOBAL + 2;
const EXCL_VAL64_GLOBAL: u32 = abi::WORK_GLOBAL + 3;
/// >>> SMP ONLY: the LAYOUT offset of this instance's worker's PREEMPT word, exported as
/// [`abi::PREEMPT_EXPORT`]. The back-edge fuel check also yields when that word is non-zero,
/// which is how another worker takes the CPU back from a thread mid-loop: the frame gate
/// closing, or a higher-priority thread becoming runnable on the same worker. Without it such
/// a thread gives the worker up only when its fuel runs out - MEASURED 4-5 ms of every frame
/// waiting on spinning threads to notice the frame had ended.
///
/// The word lives in the host-mirror page, above every mirrored slot and the kernel mutex
/// table ([`abi::PREEMPT_SLOT_BASE`] + worker), so an address in the layout reaches it through
/// the ordinary host-offset shift. Initialised to a slot no worker ever sets, so an instance
/// the host has not pointed yet never yields on it.
const PREEMPT_GLOBAL: u32 = abi::WORK_GLOBAL + 4;
/// >>> SMP ONLY: the per-instance thread words and elided-yield counter - see
/// `InlineOp::ThreadWord` / `InlineOp::SmpDelayYield`. Set by the host before every resume.
const THREAD_ID_GLOBAL: u32 = abi::WORK_GLOBAL + 5;
const CUR_THREAD_GLOBAL: u32 = abi::WORK_GLOBAL + 6;
const ELIDE_GLOBAL: u32 = abi::WORK_GLOBAL + 7;
/// >>> SMP ONLY: the monitor VERSION the last `LDREX` read for its address's bucket - see
/// [`abi::SMP_EXCL_VER_SLOT`] and `emit_store_excl`.
const EXCL_VER_GLOBAL: u32 = abi::WORK_GLOBAL + 8;

/// Assemble the full wasm module for `funcs`. `func_index` maps a guest function
/// address to its wasm function index. `mem_bytes` sizes the guest linear memory;
/// `base` is the guest image base for the address rebase.
///
/// # Indirect-call dispatch
/// Guest `blx`/`bx reg` targets a runtime function-pointer, which the dispatcher
/// ([`emit_dispatch`]) resolves to a translated function. Resolution is O(log n):
/// the ascending guest addresses of all `funcs` are emitted as a data segment just
/// above the guest region, the dispatcher binary-searches it, and a `call_indirect`
/// through a dense funcref table (`table[i]` = the i-th function in ascending order)
/// jumps to the match. The search array is small (4 bytes per function) and stays
/// hot in cache; the funcref table is the only per-instance cost (one funcref per
/// function), which matters because the preemptive scheduler instantiates the module
/// once per guest thread.
pub fn emit_module(
    funcs: Vec<Func>,
    func_index: &BTreeMap<u32, u32>,
    base: u32,
    mem_bytes: u32,
    inline_imports: &[crate::InlineImport],
    import_memory: bool,
    host_off: u32,
) -> EmitOutput {
    let addrs: Vec<u32> = funcs.iter().map(|f| f.addr).collect();
    let guest_instructions: u64 =
        funcs.iter().flat_map(|f| f.blocks.iter()).map(|b| u64::from(b.arm_count)).sum();
    emit_module_streamed(
        addrs,
        guest_instructions,
        funcs.into_iter(),
        func_index,
        base,
        mem_bytes,
        inline_imports,
        import_memory,
        host_off,
    )
}

/// The module's STATE as exports: the memory, the table, and every global - by index
/// (`abi::global_export`, which is how a side module links to them) and by the names the hosts
/// read the guest's registers through. A side module exports the very same list, of the very
/// same items it imported, so a host function that reads the CALLER's registers through its
/// exports finds them whichever module's code made the call (see `emit_side_module`). A global
/// exported under several names is still one global.
fn state_exports(exports: &mut ExportSection, globals: u32) {
    exports.export(abi::MEMORY_EXPORT, ExportKind::Memory, 0);
    exports.export(abi::TABLE_EXPORT, ExportKind::Table, 0);
    for i in 0..globals {
        exports.export(&abi::global_export(i), ExportKind::Global, i);
    }
    for i in 0..abi::REG_COUNT {
        exports.export(&abi::reg_export(i), ExportKind::Global, abi::reg_global(i));
    }
    for f in [abi::Flag::N, abi::Flag::Z, abi::Flag::C, abi::Flag::V] {
        exports.export(abi::flag_export(f), ExportKind::Global, abi::flag_global(f));
    }
    // Export the VFP/NEON register file so the host can seed/read FP state (tests,
    // GXM capture). S0..S31 (i32), Q8..Q15 (v128), and the FP flags. The host only
    // marshals the low-bank S registers; the v128 quads are exported for
    // completeness (JS cannot read them, but native hosts and tools can).
    for n in 0..abi::VFP_S_COUNT as u8 {
        exports.export(&abi::vfp_s_export(n), ExportKind::Global, abi::vfp_s_global(n));
    }
    for q in abi::VFP_Q_HI_FIRST as u8..(abi::VFP_Q_HI_FIRST + abi::VFP_Q_HI_COUNT) as u8 {
        exports.export(&abi::vfp_qhi_export(q), ExportKind::Global, abi::vfp_qhi_global(q));
    }
    for f in [abi::Flag::N, abi::Flag::Z, abi::Flag::C, abi::Flag::V] {
        exports.export(abi::fp_flag_export(f), ExportKind::Global, abi::fp_flag_global(f));
    }
    // The guest-PC tracker, so the host can read the faulting block address on a trap
    // (zero unless `VITASLOP_TRACK_PC` is set at emit time; see `track_pc`).
    exports.export(abi::GUEST_PC_EXPORT, ExportKind::Global, GUEST_PC_GLOBAL);
    // The per-thread pointer, so the host seeds each thread's TLS base at instantiation.
    exports.export(abi::TP_EXPORT, ExportKind::Global, abi::TP_GLOBAL);
    // The software fuel counter, so a host can see how much of a thread's quantum is
    // left. Always exported (like `guest_pc`) so the export list does not depend on a
    // build option; it reads 0 and never moves unless fuel was asked for.
    exports.export(abi::FUEL_EXPORT, ExportKind::Global, abi::WORK_GLOBAL);
    if smp() {
        exports.export(abi::PREEMPT_EXPORT, ExportKind::Global, PREEMPT_GLOBAL);
        exports.export(abi::THREAD_ID_EXPORT, ExportKind::Global, THREAD_ID_GLOBAL);
        exports.export(abi::CUR_THREAD_EXPORT, ExportKind::Global, CUR_THREAD_GLOBAL);
        exports.export(abi::ELIDE_EXPORT, ExportKind::Global, ELIDE_GLOBAL);
    }
}

/// The type indices every module this emitter makes declares, main or side, in this order.
const HOST_TY: u32 = 0;
const GUEST_TY: u32 = 1;
const DISPATCH_TY: u32 = 2;
const MISS_TY: u32 = 3;

fn module_types() -> TypeSection {
    let mut types = TypeSection::new();
    types.ty().function([ValType::I32], []); // HOST_TY: svc / import: (i32) -> ()
    types.ty().function([], []); // GUEST_TY: guest function: () -> ()
    types.ty().function([ValType::I32, ValType::I32], []); // DISPATCH_TY: (target, caller) -> ()
    types.ty().function([ValType::I32, ValType::I32], [ValType::I32]); // MISS_TY: -> slot
    types
}

/// The host function imports, which take the low function indices of every module (main or
/// side) in this order - `SVC_FUNC`, `IMPORT_FUNC`, `DISPATCH_MISS_FUNC`, `IMPORT_FAST_FUNC`.
fn host_imports() -> ImportSection {
    let mut imports = ImportSection::new();
    imports.import(abi::IMPORT_MODULE, abi::SVC_NAME, wasm_encoder::EntityType::Function(HOST_TY));
    imports.import(abi::IMPORT_MODULE, abi::IMPORT_NAME, wasm_encoder::EntityType::Function(HOST_TY));
    // `env.dispatch_miss(target, caller) -> slot`: called when an indirect call resolves to
    // no known function (see `emit_dispatch`).
    imports.import(abi::IMPORT_MODULE, abi::DISPATCH_MISS_NAME, wasm_encoder::EntityType::Function(MISS_TY));
    // `env.import_fast(selector)`: the same trap as `env.import` for a NID the host has
    // named as never suspending - see `InlineOp::Fast`.
    imports.import(abi::IMPORT_MODULE, abi::IMPORT_FAST_NAME, wasm_encoder::EntityType::Function(HOST_TY));
    imports
}

/// The linear memory a main module imports (`import_memory`) or defines, spanning
/// `total_pages` of layout. A side module imports the same type.
fn memory_type(import_memory: bool, host_off: u32, total_pages: u64) -> MemoryType {
    if import_memory && host_off != 0 {
        // >>> THE GUEST REGION INSIDE THE HOST'S OWN MEMORY (see `Program::host_off`).
        // The memory is the host module's, so it is not fixed - it grows with the host's
        // heap. The minimum declared is the end of the guest layout, so instantiation fails
        // by name if the host has not reserved that far. An unshared host memory declares no
        // maximum, so neither does the import; a SHARED one (the wasm-threads bundle) must
        // declare one, and so must its import - see `SHARED_HOST_MEMORY`.
        let end_pages = (host_off as u64 + total_pages * abi::PAGE_SIZE as u64).div_ceil(abi::PAGE_SIZE as u64);
        let shared = shared_host_memory();
        MemoryType {
            minimum: end_pages,
            maximum: shared.then_some(SHARED_MEMORY_MAX_PAGES),
            memory64: false,
            shared,
            page_size_log2: None,
        }
    } else if import_memory {
        // A shared memory must declare a maximum; the guest never grows memory, so
        // pin max == min at the provisioned size (guest region + dispatch table).
        MemoryType {
            minimum: total_pages,
            maximum: Some(total_pages),
            memory64: false,
            shared: true,
            page_size_log2: None,
        }
    } else {
        MemoryType { minimum: total_pages, maximum: None, memory64: false, shared: false, page_size_log2: None }
    }
}

/// The main module's funcref table over its `n` functions; growable, for side modules.
fn table_type(n: u32) -> TableType {
    TableType { element_type: RefType::FUNCREF, table64: false, minimum: n as u64, maximum: None, shared: false }
}

/// Every global a module has, with its initial value, in index order. A side module imports
/// them all by type, so the indices its code names are these.
fn module_globals(mirror_off: Option<u64>) -> Vec<(GlobalType, ConstExpr)> {
    let i32_global = GlobalType { val_type: ValType::I32, mutable: true, shared: false };
    let v128_global = GlobalType { val_type: ValType::V128, mutable: true, shared: false };
    let i64_global = GlobalType { val_type: ValType::I64, mutable: true, shared: false };
    let zero = || (i32_global, ConstExpr::i32_const(0));
    let mut g = Vec::new();
    // Globals, in ABI order: 16 registers + 4 integer flags (i32), then the VFP/NEON
    // register file - 32 single-precision S registers (raw-bit i32) and 8 upper
    // quad registers Q8..Q15 (v128) - then 4 FP condition flags (i32).
    g.extend((0..abi::GLOBAL_COUNT).map(|_| zero()));
    g.extend((0..abi::VFP_S_COUNT).map(|_| zero()));
    g.extend((0..abi::VFP_Q_HI_COUNT).map(|_| (v128_global, ConstExpr::v128_const(0))));
    g.extend((0..abi::FP_FLAG_COUNT).map(|_| zero()));
    // Three extra i32 globals, always present so their indices are stable and unused
    // (zero, no runtime cost) in a normal build: the store watchpoint's "armed" latch
    // (see `watch_store_addr`), the guest-PC tracker (see `track_pc`), and the
    // read-watchpoint match counter (see `watch_read_skip`).
    g.push(zero()); // WATCH_ARMED_GLOBAL
    g.push(zero()); // GUEST_PC_GLOBAL
    g.push(zero()); // WATCH_READ_COUNT_GLOBAL
    // The per-thread pointer (TPIDRURO / TLS base). Per-instance, set by the host at
    // thread instantiation; read by `MRC p15,0,Rt,c13,c0,3` (see `abi::TP_GLOBAL`).
    g.push(zero()); // TP_GLOBAL
    g.push(zero()); // WATCH_STORE_COUNT_GLOBAL
    // The software WORK counter (see `emit_fuel_check` and `abi::WORK_GLOBAL`): guest
    // instructions in its high half, operators since the last yield in its low half. Both
    // start at zero - the operator half counts UP to the interval now, so a fresh thread
    // is at the START of its quantum rather than needing to be seeded with one.
    g.push((i64_global, ConstExpr::i64_const(0))); // WORK_GLOBAL
    if smp() {
        // The per-instance exclusive monitor - see `EXCL_ADDR_GLOBAL`.
        g.push(zero()); // EXCL_ADDR_GLOBAL
        g.push(zero()); // EXCL_VAL_GLOBAL
        g.push((i64_global, ConstExpr::i64_const(0))); // EXCL_VAL64_GLOBAL
        // The preempt word's layout offset - see `PREEMPT_GLOBAL`. The mirror page exists in
        // every build, so the "never set" slot is always a real, zero word.
        let never = mirror_off.map_or(0, |m| m + 4 * u64::from(abi::PREEMPT_SLOT_BASE - 1));
        g.push((i32_global, ConstExpr::i32_const(never as i32))); // PREEMPT_GLOBAL
        g.push(zero()); // THREAD_ID_GLOBAL
        g.push(zero()); // CUR_THREAD_GLOBAL
        g.push(zero()); // ELIDE_GLOBAL
        g.push(zero()); // EXCL_VER_GLOBAL
    }
    g.push(zero()); // ret_global(): where the last guest return went - see `nonlocal_returns`
    g
}

/// The RUNTIME ENTRY TABLE: guest code found at run time, by address - see
/// [`crate::transpile_side`]. One page of open-addressed `(target, slot)` word pairs, keyed by
/// the target with its Thumb bit cleared (0 = an empty pair); `slot` is the funcref table index
/// the target's translation was installed at. The HOST writes it, value first and key last;
/// the main module's dispatcher only reads it.
pub const RUNTIME_ENTRY_PAIRS: u32 = abi::PAGE_SIZE / 8;
/// How many runtime entries a run may make before it fails: half the table, so a probe always
/// ends at an empty pair within a few steps. A title that wants more than this is not leaving
/// a few entries undiscovered - it is generating code, or discovery is broken - and it is
/// stopped by name rather than allowed to slow down without a word.
pub const RUNTIME_ENTRY_LIMIT: u32 = RUNTIME_ENTRY_PAIRS / 2;

/// The pair the probe for `target` (Thumb bit cleared) starts at. Shared by the dispatcher's
/// emitted probe and the host's insert, which must agree.
pub fn runtime_entry_hash(target: u32) -> u32 {
    ((target >> 1).wrapping_mul(0x9E37_79B1)) >> (32 - RUNTIME_ENTRY_PAIRS.trailing_zeros())
}

/// Where a module's blocks sit in linear memory, in layout offsets. Computed by [`plan_layout`]
/// for a main module and again, identically, for every side module made against it.
struct Layout {
    /// Translated functions in the main module.
    n: u32,
    /// The dispatcher's ascending address table.
    addr_table_off: u64,
    /// The dispatcher's bucket index over the address table (see [`dispatch_buckets`]).
    buckets: Option<(u32, Vec<u32>)>,
    /// The host mirror block.
    mirror_off: Option<u64>,
    /// The "diagnostics armed" word.
    arm_word_off: Option<u64>,
    /// The guest-store dirty map.
    dirty_off: Option<u64>,
    /// The runtime entry table (see [`RUNTIME_ENTRY_PAIRS`]).
    runtime_off: u64,
    /// Pages the whole layout spans.
    total_pages: u32,
    /// The inline imports, placed against the mirror block.
    inline: InlineImports,
}

/// Lay out a module over `addrs` (the main module's ascending function addresses) and set this
/// thread's layout cells (the armed word, the exclusive monitor, the dirty map, ...) for the
/// emission that follows. A pure function of its inputs and this thread's emit settings, which
/// is what lets a side module emitted later, on another thread, agree with its main module
/// about every offset.
fn plan_layout(addrs: &[u32], mem_bytes: u32, inline_imports: &[crate::InlineImport]) -> Layout {
    // The guest region occupies whole pages from offset 0; the dispatch address
    // table is appended immediately above it (page-aligned), so the module declares
    // more pages than the guest itself uses. `addr_table_off` is the byte offset of
    // that table, and `n` its entry count (one 4-byte ascending guest address per
    // translated function).
    let n = addrs.len() as u32;
    let guest_pages = (mem_bytes as u64).div_ceil(abi::PAGE_SIZE as u64).max(1);
    let addr_table_off = guest_pages * abi::PAGE_SIZE as u64;
    // The BUCKET INDEX rides directly behind the address table (see `dispatch_buckets`):
    // one u32 per `1 << DISPATCH_BUCKET_SHIFT` bytes of guest code, plus a sentinel.
    let buckets = dispatch_buckets(addrs);
    let addr_table_bytes = n as u64 * 4 + buckets.as_ref().map_or(0, |(_, b)| b.len() as u64 * 4);
    let addr_table_pages = addr_table_bytes.div_ceil(abi::PAGE_SIZE as u64);
    // One more page above the dispatch table holds the "diagnostics armed" word
    // (see `arm_at_frame`), and only when that knob is set - an ordinary build's
    // memory layout is unchanged. Its own page, so no guest allocation or dispatch
    // entry can ever share a cache line with it.
    //
    // Above those, and only when something actually reads it, one page holds the
    // HOST MIRROR block (see `crate::InlineOp::LoadMirror`). It is placed here for
    // the same reason as the armed word: outside the guest region, so no guest
    // allocation can reach it and no guest store can corrupt it.
    // Sized from the TOP slot each op touches, not its base: a pair form reads two words,
    // and sizing from the base would leave its high word past the end of the page.
    // The EXCLUSIVE MONITOR lives in this block too, and unlike every inline import it is
    // not optional: any title may execute `LDREX`, so the block is reserved whether or not a
    // single host call was inlined. `Some` unconditionally, therefore, sized to whichever
    // slot is higher.
    let mirror_slots = Some(
        inline_imports
            .iter()
            .filter_map(|i| i.op.top_mirror_slot())
            .max()
            .map_or(EXCL_SLOT, |top| top.max(EXCL_SLOT)),
    );
    if let Some(top) = mirror_slots {
        assert!(
            top < MIRROR_SLOTS_PER_PAGE,
            "host-mirror slot {top} does not fit the one-page block ({MIRROR_SLOTS_PER_PAGE} slots)",
        );
    }
    let mirror_off =
        mirror_slots.map(|_| (guest_pages + addr_table_pages) * abi::PAGE_SIZE as u64);
    PROF_PREEMPT_BASE.with(|c| c.set(mirror_off.map(|m| m + 4 * u64::from(abi::PREEMPT_SLOT_BASE))));
    // ONE diagnostics page carries both the "armed" word (+0) and the store-watchpoint match
    // counter (+4). It is allocated when EITHER is wanted, so a watchpoint gets a counter in
    // SHARED memory even without a frame gate - see `WATCH_COUNT_OFF` for why a wasm global
    // was the wrong home for it.
    let diag_page =
        arm_at_frame().is_some() || watch_store_addr().is_some() || watch_read_addr().is_some();
    let diag_off = diag_page.then(|| {
        (guest_pages + addr_table_pages + u64::from(mirror_off.is_some())) * abi::PAGE_SIZE as u64
    });
    let arm_word_off = arm_at_frame().and(diag_off);
    ARM_WORD_OFF.with(|c| c.set(arm_word_off.unwrap_or(0)));
    // Where the exclusive monitor's word landed, for the `LDREX`/`STREX` emission below.
    EXCL_OFF.with(|c| c.set(mirror_off.map_or(0, |base| base + EXCL_SLOT as u64 * 4)));
    EXCL_VER_OFF.with(|c| c.set(mirror_off.map_or(0, |base| base + u64::from(abi::SMP_EXCL_VER_SLOT) * 4)));
    WATCH_COUNT_OFF.with(|c| {
        c.set(if watch_store_addr().is_some() { diag_off.map_or(0, |o| o + 4) } else { 0 })
    });
    // The runtime entry table's page, in every build: which titles reach code at run time
    // that discovery never saw is exactly what cannot be known when the module is made.
    let runtime_off =
        (guest_pages + addr_table_pages + u64::from(mirror_off.is_some()) + u64::from(diag_page))
            * abi::PAGE_SIZE as u64;
    let pages_below_dirty =
        guest_pages + addr_table_pages + u64::from(mirror_off.is_some()) + u64::from(diag_page) + 1;
    // The GUEST-STORE DIRTY MAP tops the layout, one byte per 4 KB page - see
    // `emit_dirty_mark`. It covers the WHOLE linear memory, itself included, rather
    // than only the guest region: the mark is emitted before its store, so a store to
    // an address outside the guest region would otherwise index past the map, and
    // "off the end of the map" must not mean "into the next block". Covering
    // everything makes any in-memory address a valid index, and an address past the
    // end of memory traps on the mark exactly as it would have on the store.
    //
    // The map's granule is [`DIRTY_SHIFT`] (4 KB), which is NOT the wasm page (64 KB):
    // one byte per 4 KB of the memory, so an index is a plain `addr >> 12` on the
    // hottest path in the module. Sizing is self-referential (the map's own pages need
    // bytes of map), so it is solved by iterating to a fixed point - two rounds at any
    // real size.
    let mut dirty_pages = 0u64;
    if dirty_tracking() {
        loop {
            let total_bytes = (pages_below_dirty + dirty_pages) * abi::PAGE_SIZE as u64;
            let block_bytes = DIRTY_MAP_OFF + (total_bytes >> DIRTY_SHIFT);
            let next = block_bytes.div_ceil(abi::PAGE_SIZE as u64);
            if next == dirty_pages {
                break;
            }
            dirty_pages = next;
        }
    }
    let dirty_off =
        (dirty_pages > 0).then(|| pages_below_dirty * abi::PAGE_SIZE as u64);
    DIRTY_OFF.with(|c| c.set(dirty_off.unwrap_or(0)));
    let total_pages = pages_below_dirty + dirty_pages;
    // Built here rather than at the top of the function because an inline mirror read
    // needs the block's address, which is part of the layout just computed.
    let inline = InlineImports::new(inline_imports, mem_bytes, mirror_off);
    Layout {
        n,
        addr_table_off,
        buckets,
        mirror_off,
        arm_word_off,
        dirty_off,
        runtime_off,
        total_pages: u32::try_from(total_pages).expect("a wasm32 layout is at most 65,536 pages"),
        inline,
    }
}

/// [`emit_module`] for functions that are PRODUCED as they are emitted: `funcs` yields
/// them one at a time, in the ascending order of `addrs` (which names every one up front,
/// since the address table and the funcref table are sized before the code section), and
/// `guest_instructions` is their total `arm_count`. A caller that lifts each function
/// just before it is written holds ONE function's IR at a time instead of the program's -
/// see `transpile_lenient`.
#[allow(clippy::too_many_arguments)]
pub fn emit_module_streamed(
    addrs: Vec<u32>,
    guest_instructions: u64,
    funcs: impl Iterator<Item = Func>,
    func_index: &BTreeMap<u32, u32>,
    base: u32,
    mem_bytes: u32,
    inline_imports: &[crate::InlineImport],
    import_memory: bool,
    host_off: u32,
) -> EmitOutput {
    // Every emitted memory access on this thread is shifted by this from here on - see
    // `Body::raw`. A host offset only makes sense for an imported memory: a self-contained
    // module's memory starts where its layout starts.
    assert!(host_off == 0 || import_memory, "a host offset needs an imported memory");
    HOST_OFF.with(|c| c.set(host_off as u64));
    // >>> THE FUNCTIONS ARE TAKEN BY VALUE AND DROPPED ONE BY ONE AS THEY ARE EMITTED.
    //
    // The lifted IR of one retail title is 7.5 million statements at 80 bytes each - about
    // 605 MB of statement vectors before the blocks and maps that hold them - and its module
    // is 369 MB. The old shape held all of the IR for the whole of emission and then held
    // the module TWICE (the code section's own buffer, then the copy `Module::finish` made
    // of everything), so the transpile worker of that title peaked at 3,884 MB against
    // wasm32's 4,096 MB ceiling: 212 MB from failing on a desktop, and the first thing a
    // phone hits. Emission now frees each function's IR as its body is written, and the
    // bodies go straight into the final byte vector (see the code section below), so the
    // peak is the IR alone and the module grows into the room the IR gives back.
    let types = module_types();
    let func_ty = GUEST_TY;
    let dispatch_ty = DISPATCH_TY;

    let Layout { n, addr_table_off, buckets, mirror_off, arm_word_off, dirty_off, runtime_off, total_pages, inline } =
        plan_layout(&addrs, mem_bytes, inline_imports);
    let total_pages = total_pages as u64;

    // Preemptive multithreading (the native `ThreadedScheduler`) runs each guest
    // thread as its own instance so their register globals stay independent, but
    // they must share one address space. wasm gives us exactly one tool for that:
    // a `shared` linear memory imported into every instance. When `import_memory`
    // is set the module imports `env.memory` (shared, fixed size) instead of
    // defining its own; single-instance hosts leave it off and get the original
    // self-contained module unchanged. The memory index is 0 either way (it is the
    // only memory), so every load/store and the `memory` export are identical.
    let mut imports = host_imports();
    // An SMP module is still a valid module over an UNSHARED memory (wasm atomics are defined
    // on one), which is what lets the single-threaded ARM conformance corpus run it to prove the
    // exclusive forms equal to the oracle. Running it on several workers needs a shared memory,
    // and that is the web host's check to make, not the emitter's.
    let memory = memory_type(import_memory, host_off, total_pages);
    if import_memory {
        imports.import(abi::IMPORT_MODULE, abi::MEMORY_EXPORT, wasm_encoder::EntityType::Memory(memory));
    }

    let mut function_section = FunctionSection::new();
    for _ in &addrs {
        function_section.function(func_ty);
    }
    // The indirect-call dispatcher: `(target, caller)`. It binary-searches the address
    // table and `call_indirect`s the match, or reports an unmapped target to
    // `dispatch_miss` - see `emit_dispatch`.
    function_section.function(dispatch_ty);
    // The instance reset (see `abi::RESET_EXPORT` and `emit_reset`), appended AFTER the
    // dispatcher so no existing function index moves - the funcref table's entries and
    // every wasm-backtrace-to-guest-function mapping are stated in terms of them.
    function_section.function(func_ty);

    // The dense funcref table the dispatcher's `call_indirect` jumps through:
    // `table[i]` is the i-th translated function in ascending-address order, so the
    // index the binary search returns indexes it directly. Sized to the function count
    // (this is the only per-instance dispatch cost) and growable: code found at run time
    // is installed above the main module's functions (see `crate::transpile_side`).
    let mut tables = TableSection::new();
    tables.table(table_type(n));

    let mut mems = MemorySection::new();
    if !import_memory {
        mems.memory(memory);
    }

    let module_globals = module_globals(mirror_off);
    let mut globals = GlobalSection::new();
    for (ty, init) in &module_globals {
        globals.global(*ty, init);
    }

    let mut exports = ExportSection::new();
    state_exports(&mut exports, module_globals.len() as u32);

    // Populate the dense funcref table: table[i] = the i-th translated function
    // (wasm index IMPORT_FUNCS + i), matching the ascending-address order of `funcs`
    // and of the address table the dispatcher searches. One contiguous active
    // segment; skipped when there are no functions (an empty table needs no init).
    let mut elements = ElementSection::new();
    if n > 0 {
        let entries: Vec<u32> = (0..n).map(|i| IMPORT_FUNCS + i).collect();
        elements.active(Some(0), &ConstExpr::i32_const(0), Elements::Functions(Cow::Owned(entries)));
    }

    if function_exports() {
        for (i, addr) in addrs.iter().enumerate() {
            exports.export(&abi::func_export(*addr), ExportKind::Func, IMPORT_FUNCS + i as u32);
        }
    }
    exports.export(abi::DISPATCH_EXPORT, ExportKind::Func, IMPORT_FUNCS + n);
    exports.export(abi::RESET_EXPORT, ExportKind::Func, IMPORT_FUNCS + n + 1);

    // The dispatcher's search array: each function's guest address as a little-endian
    // u32, in ascending order (so a binary search finds a target and its dense index
    // in one shot). Emitted as an active data segment just above the guest region, so
    // it initializes at instantiation with no host cooperation.
    let mut data = DataSection::new();
    if n > 0 {
        let mut bytes = Vec::with_capacity(addrs.len() * 4);
        for addr in &addrs {
            bytes.extend_from_slice(&addr.to_le_bytes());
        }
        if let Some((_, b)) = buckets.as_ref() {
            for i in b {
                bytes.extend_from_slice(&i.to_le_bytes());
            }
        }
        data.active(0, &ConstExpr::i32_const((addr_table_off + host_off as u64) as i32), bytes);
    }

    // Every section before the code, through the encoder's own builder...
    let mut module = Module::new();
    module
        .section(&types)
        .section(&imports)
        .section(&function_section)
        .section(&tables)
        .section(&mems)
        .section(&globals)
        .section(&exports)
        .section(&elements);
    // ...and from here on the bytes are written DIRECTLY. `Module::section` copies a
    // finished section into its buffer, which for a 369 MB code section means holding
    // the module twice at the moment of the copy. Instead the code section's header is
    // written with a padded size, each function body is encoded straight into the
    // module's buffer as its IR is consumed, and the size is patched afterwards. A
    // non-minimal LEB128 is what the format allows for exactly this purpose.
    let mut wasm = module.finish();
    // Sized ONCE, from the guest instruction count, so the buffer never has to double
    // and copy itself while the IR is still resident. MEASURED: 21.36 wasm operators
    // per guest instruction and 42.4 bytes of module per guest instruction on the
    // largest title here; 48 leaves room for a wider title without a second copy.
    wasm.reserve(usize::try_from(guest_instructions.saturating_mul(48)).unwrap_or(0));
    wasm.push(CODE_SECTION_ID);
    let size_at = wasm.len();
    wasm.extend_from_slice(&[0x80, 0x80, 0x80, 0x80, 0x00]);
    let contents_at = wasm.len();
    (n + 2).encode(&mut wasm);
    let mut expansion = Expansion::default();
    let mut emitted = 0usize;
    for func in funcs {
        assert_eq!(func.addr, addrs[emitted], "functions must arrive in the order `addrs` names them");
        emit_func(&func, func_index, base, &inline, &mut expansion).encode(&mut wasm);
        emitted += 1;
        // `func` drops here: its IR is not needed again.
    }
    assert_eq!(emitted, addrs.len(), "every function `addrs` names must be emitted");
    emit_dispatch(n, addr_table_off, buckets.as_ref().map(|(base, b)| (*base, b.len() as u32 - 1)), runtime_off)
        .encode(&mut wasm);
    emit_reset().encode(&mut wasm);
    let contents_len = u32::try_from(wasm.len() - contents_at)
        .expect("a wasm code section is at most 4 GB");
    wasm[size_at..size_at + 5].copy_from_slice(&padded_leb128(contents_len));
    data.append_to(&mut wasm);

    // Optional debug `name` section (see `emit_wasm_names`): map each wasm function
    // index to a human-readable name so trap backtraces symbolize directly. Imports
    // occupy indices 0..IMPORT_FUNCS, guest functions IMPORT_FUNCS.., and the
    // dispatcher is last. Emitted only when opted in; the module is otherwise
    // byte-identical to a shipped build.
    if emit_wasm_names() {
        let mut names = NameMap::new();
        names.append(SVC_FUNC, "svc");
        names.append(IMPORT_FUNC, "host_import");
        names.append(DISPATCH_MISS_FUNC, "dispatch_miss");
        names.append(IMPORT_FAST_FUNC, "host_import_fast");
        for (i, addr) in addrs.iter().enumerate() {
            names.append(IMPORT_FUNCS + i as u32, &format!("g_{addr:08x}"));
        }
        names.append(IMPORT_FUNCS + n, "dispatch");
        names.append(IMPORT_FUNCS + n + 1, "reset");
        let mut name_section = NameSection::new();
        name_section.functions(&names);
        name_section.append_to(&mut wasm);
    }
    EmitOutput {
        wasm,
        mem_pages: total_pages as u32,
        arm_word_off,
        mirror_off,
        dirty_off,
        runtime_off,
        expansion,
    }
}

/// The wasm section id of the code section.
const CODE_SECTION_ID: u8 = 10;

/// `v` as a five-byte unsigned LEB128 - the non-minimal form the format permits, so a
/// section's size can be written before its contents are and patched afterwards.
fn padded_leb128(v: u32) -> [u8; 5] {
    let mut out = [0u8; 5];
    for (i, b) in out.iter_mut().enumerate() {
        *b = ((v >> (7 * i)) & 0x7f) as u8 | if i < 4 { 0x80 } else { 0 };
    }
    out
}

/// Emit the instance RESET function: `() -> ()`, exported as [`abi::RESET_EXPORT`].
///
/// It writes every per-instance global back to the value the globals section gives it at
/// instantiation, IN THE SAME ORDER that section declares them - the whole ARM register
/// file and flags, the VFP/NEON file (S registers, the Q8..Q15 quads, the FP flags), the
/// diagnostic latches, `tp`, and the fuel counter. After this call an instance is
/// indistinguishable from a fresh one, which is what lets a host REUSE it for the next
/// guest thread instead of instantiating the module again.
///
/// # Why that matters here
/// An instance of a retail title is a funcref table with one entry per translated
/// function - 106,572 of them on one measured title - and every instantiation allocates
/// and eagerly initializes the whole table. A guest that creates a thread per frame
/// therefore hands the browser's GC a fresh copy of that table sixty times a second; the
/// measured renderer went from 875 MB to 2.19 GB in five seconds and was killed.
///
/// # It is emitted UNBILLED
/// Deliberately built as a raw `Function` rather than through [`Body`]: this is host
/// bookkeeping, not guest execution, and billing it would charge the game clock for work
/// the device never does (and would differ between the two engines, since only the
/// browser reuses instances).
fn emit_reset() -> Function {
    let mut f = Function::new([]);
    let mut g = 0u32;
    let zero_i32 = |f: &mut Function, g: &mut u32| {
        f.instruction(&W::I32Const(0));
        f.instruction(&W::GlobalSet(*g));
        *g += 1;
    };
    // 16 registers + the 4 integer flags.
    for _ in 0..abi::GLOBAL_COUNT {
        zero_i32(&mut f, &mut g);
    }
    // S0..S31, as raw bits.
    for _ in 0..abi::VFP_S_COUNT {
        zero_i32(&mut f, &mut g);
    }
    // Q8..Q15. These are the reason this function exists: a `v128` global cannot be read
    // or written from JavaScript at all, so a host-side reset could never clear them.
    for _ in 0..abi::VFP_Q_HI_COUNT {
        f.instruction(&W::V128Const(0));
        f.instruction(&W::GlobalSet(g));
        g += 1;
    }
    // The 4 FP condition flags.
    for _ in 0..abi::FP_FLAG_COUNT {
        zero_i32(&mut f, &mut g);
    }
    // The diagnostic latches, `tp`, and the store-watchpoint counter, in the order
    // `emit_module` declares them: WATCH_ARMED, GUEST_PC, WATCH_READ_COUNT, TP,
    // WATCH_STORE_COUNT. `tp` is among them: it is per-THREAD, so a reused instance that
    // kept the previous thread's TLS base would reach another thread's `__thread`
    // variables. The host sets the new thread's value right after this call.
    for _ in 0..5 {
        zero_i32(&mut f, &mut g);
    }
    // A hard assert, not a debug one: this runs ONCE per emit, and if the globals section
    // ever grows a field without this walk growing with it, the reset would quietly write
    // the wrong globals and a reused instance would carry a previous thread's state.
    assert_eq!(
        g,
        abi::WORK_GLOBAL,
        "emit_reset must walk the globals section in declaration order; it stopped at {g} \
         but the work counter is global {}",
        abi::WORK_GLOBAL,
    );
    // The work counter, BOTH halves, exactly as instantiation leaves them. A reused
    // instance that carried the previous thread's instruction total would make the
    // scheduler's next delta enormous, which is a game clock that jumps by hours - and one
    // that carried its operator half would preempt the new thread almost immediately.
    f.instruction(&W::I64Const(0));
    f.instruction(&W::GlobalSet(abi::WORK_GLOBAL));
    // An SMP build's per-instance monitor: a reused instance must not carry the previous
    // thread's armed `LDREX` into the next thread's first `STREX`.
    if smp() {
        f.instruction(&W::I32Const(0));
        f.instruction(&W::GlobalSet(EXCL_ADDR_GLOBAL));
        f.instruction(&W::I32Const(0));
        f.instruction(&W::GlobalSet(EXCL_VAL_GLOBAL));
        f.instruction(&W::I64Const(0));
        f.instruction(&W::GlobalSet(EXCL_VAL64_GLOBAL));
    }
    f.instruction(&W::End);
    f
}

thread_local! {
    /// While a SIDE module is emitted on this thread: the main module's ascending function
    /// addresses, so a direct call to one of them goes through its slot in the shared table
    /// (`table[i]` is the main module's i-th function).
    static SIDE_MAIN: std::cell::RefCell<Option<Vec<u32>>> = const { std::cell::RefCell::new(None) };
}

/// The table slot of the main module's function at `target`, while a side module is emitted.
fn side_main_slot(target: u32) -> Option<u32> {
    SIDE_MAIN.with(|m| m.borrow().as_ref().and_then(|a| a.binary_search(&target).ok()).map(|i| i as u32))
}

/// Clears the side-emission cells when a side emission ends, however it ends, so a main
/// module emitted later on the same thread is not emitted as a side module.
struct SideScope;
impl Drop for SideScope {
    fn drop(&mut self) {
        SIDE_DISPATCH.with(|c| c.set(None));
        SIDE_MAIN.with(|m| *m.borrow_mut() = None);
    }
}

/// >>> A SIDE MODULE: guest functions found at RUN time, emitted to link against a running
/// main module - see [`crate::transpile_side`].
///
/// It shares everything with the main module except its own code. Its imports are the main
/// module's host functions and memory, under the same names and in the same order, then the
/// main instance's dispatcher, table and every global (`abi::MAIN_MODULE`), all in index order
/// - so the function, global, memory and table indices its code is emitted with mean exactly
/// what they mean in the main module, and the code is emitted by the very same `emit_func`.
/// The layout is planned again from the main module's `main_addrs` with this thread's emit
/// settings (which the caller must have made the main module's - see [`EmitSettings`]).
///
/// It exports the main module's state under the main module's names (see [`state_exports`]) and
/// no function of its own. An active element segment writes its functions into the shared table at
/// `slot_base..` when it is instantiated, so the host must have grown the table that far first;
/// from then on the dispatcher reaches them through the runtime entry table.
///
/// Within the module, a direct call reaches another of its functions directly and a main
/// module function through its table slot; anything else would be a callee discovery did not
/// lift, and traps as it does in a main module.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_side_module(
    main_addrs: &[u32],
    funcs: Vec<Func>,
    slot_base: u32,
    base: u32,
    mem_bytes: u32,
    inline_imports: &[crate::InlineImport],
    import_memory: bool,
    host_off: u32,
) -> Vec<u8> {
    assert!(host_off == 0 || import_memory, "a host offset needs an imported memory");
    HOST_OFF.with(|c| c.set(host_off as u64));
    let Layout { n, mirror_off, total_pages, inline, .. } = plan_layout(main_addrs, mem_bytes, inline_imports);
    let _scope = SideScope;
    // The main module's dispatcher, imported right after the host functions.
    let dispatch = IMPORT_FUNCS;
    SIDE_DISPATCH.with(|c| c.set(Some(dispatch)));
    SIDE_MAIN.with(|m| *m.borrow_mut() = Some(main_addrs.to_vec()));

    let mut imports = host_imports();
    imports.import(abi::MAIN_MODULE, abi::DISPATCH_EXPORT, wasm_encoder::EntityType::Function(DISPATCH_TY));
    let memory = memory_type(import_memory, host_off, total_pages as u64);
    if import_memory {
        imports.import(abi::IMPORT_MODULE, abi::MEMORY_EXPORT, wasm_encoder::EntityType::Memory(memory));
    } else {
        imports.import(abi::MAIN_MODULE, abi::MEMORY_EXPORT, wasm_encoder::EntityType::Memory(memory));
    }
    imports.import(abi::MAIN_MODULE, abi::TABLE_EXPORT, wasm_encoder::EntityType::Table(table_type(n)));
    let globals = module_globals(mirror_off);
    for (i, (ty, _)) in globals.iter().enumerate() {
        imports.import(abi::MAIN_MODULE, &abi::global_export(i as u32), wasm_encoder::EntityType::Global(*ty));
    }
    // ...and hands all of it back out under the main module's names, so a host function its code
    // calls reads the registers through the caller's exports as it would from the main module.
    let mut exports = ExportSection::new();
    state_exports(&mut exports, globals.len() as u32);

    let first = IMPORT_FUNCS + 1;
    let func_index: BTreeMap<u32, u32> =
        funcs.iter().enumerate().map(|(i, f)| (f.addr, first + i as u32)).collect();
    let mut function_section = FunctionSection::new();
    for _ in &funcs {
        function_section.function(GUEST_TY);
    }
    let mut elements = ElementSection::new();
    if !funcs.is_empty() {
        let entries: Vec<u32> = (0..funcs.len() as u32).map(|i| first + i).collect();
        elements.active(
            Some(0),
            &ConstExpr::i32_const(slot_base as i32),
            Elements::Functions(Cow::Owned(entries)),
        );
    }
    let mut code = wasm_encoder::CodeSection::new();
    let mut expansion = Expansion::default();
    for func in &funcs {
        code.function(&emit_func(func, &func_index, base, &inline, &mut expansion));
    }

    let mut module = Module::new();
    module
        .section(&module_types())
        .section(&imports)
        .section(&function_section)
        .section(&exports)
        .section(&elements)
        .section(&code);
    if emit_wasm_names() {
        let mut names = NameMap::new();
        for (i, f) in funcs.iter().enumerate() {
            names.append(first + i as u32, &format!("s_{:08x}", f.addr));
        }
        let mut name_section = NameSection::new();
        name_section.functions(&names);
        module.section(&name_section);
    }
    module.finish()
}

/// Emit the indirect-call dispatcher: `(target: i32, caller: i32) -> ()`. It masks
/// the Thumb bit off the runtime function-pointer and binary-searches the ascending
/// address table (a data segment at `addr_table_off`; see [`emit_module`]) for the
/// target. On a hit it `call_indirect`s the dense funcref table at the found index
/// (`table[i]` is the i-th function in the same ascending order) and returns. On a
/// miss - a target that is no known function entry - it reports `(target, caller)` to
/// `env.dispatch_miss`, which traps with a debuggable message; the trailing
/// `unreachable` guards against the host returning instead of trapping.
///
/// Resolution is O(log n) with a search array that stays hot in cache, replacing the
/// old O(n) linear address compare. `funcs` must be in ascending-address order (it
/// is - `emit_module` receives the functions sorted), matching both the address
/// table and the funcref table.
/// Guest-code bytes per dispatch bucket, as a shift. 512 bytes holds two or three functions
/// on a retail title (22 MB of code over ~105,000 functions), so a bucket narrows the
/// dispatcher's search from ~17 dependent loads to one or two.
pub(crate) const DISPATCH_BUCKET_SHIFT: u32 = 9;

/// The dispatcher's BUCKET INDEX over `addrs` (ascending guest function addresses): for each
/// `1 << DISPATCH_BUCKET_SHIFT`-byte slice of guest code from `addrs[0]`, the index of the first
/// function at or above the slice's start - plus a final sentinel of `addrs.len()` - so the
/// functions that can start in slice `b` are exactly `buckets[b] .. buckets[b + 1]`. `None` for an
/// empty module.
///
/// >>> MEASURED: the plain binary search over a retail title's ~105,000 entries was 4.3% of the
/// busy browser worker on a football title's gameplay, ~17 dependent loads per indirect call.
pub(crate) fn dispatch_buckets(addrs: &[u32]) -> Option<(u32, Vec<u32>)> {
    let (&base, &last) = (addrs.first()?, addrs.last()?);
    let nb = ((last - base) >> DISPATCH_BUCKET_SHIFT) as usize + 1;
    let mut buckets = Vec::with_capacity(nb + 1);
    let mut i = 0usize;
    for b in 0..nb {
        let start = base + ((b as u32) << DISPATCH_BUCKET_SHIFT);
        while i < addrs.len() && addrs[i] < start {
            i += 1;
        }
        buckets.push(i as u32);
    }
    buckets.push(addrs.len() as u32);
    Some((base, buckets))
}

fn emit_dispatch(n: u32, addr_table_off: u64, buckets: Option<(u32, u32)>, runtime_off: u64) -> Function {
    // Locals beyond the two params: lo, hi, mid, v (the loaded table entry), and the target
    // as the guest branched to it, Thumb bit and all - the mode a runtime entry is made in.
    const P_TARGET: u32 = 0;
    const P_CALLER: u32 = 1;
    const L_LO: u32 = 2;
    const L_HI: u32 = 3;
    const L_MID: u32 = 4;
    const L_V: u32 = 5;
    const L_ORIG: u32 = 6;
    let mut f = Body::new();
    // Every way out calls the found function last, so it is a tail call when they are on:
    // the dispatcher's own frame is not left on the stack under every guest call.
    let call = |table_index| {
        if tail_calls() {
            W::ReturnCallIndirect { type_index: GUEST_TY, table_index }
        } else {
            W::CallIndirect { type_index: GUEST_TY, table_index }
        }
    };

    // target &= ~1  (clear the Thumb bit; function addresses are even).
    f.instruction(&W::LocalGet(P_TARGET));
    f.instruction(&W::LocalTee(L_ORIG));
    f.instruction(&W::I32Const(!1));
    f.instruction(&W::I32And);
    f.instruction(&W::LocalSet(P_TARGET));

    // block $done { loop $loop { ... } }  -- breaking to $done means "not found".
    f.instruction(&W::Block(BlockType::Empty));
    match buckets {
        // lo/hi from the bucket index: b = (target - base) >> SHIFT, and a target below the
        // base wraps to a huge b, which the bound sends to the miss arm with every other
        // out-of-range address.
        Some((base, nb)) => {
            let bucket_off = addr_table_off + n as u64 * 4;
            f.instruction(&W::LocalGet(P_TARGET));
            f.instruction(&W::I32Const(base as i32));
            f.instruction(&W::I32Sub);
            f.instruction(&W::I32Const(DISPATCH_BUCKET_SHIFT as i32));
            f.instruction(&W::I32ShrU);
            f.instruction(&W::LocalTee(L_MID));
            f.instruction(&W::I32Const(nb as i32));
            f.instruction(&W::I32GeU);
            f.instruction(&W::BrIf(0)); // -> $done
            f.instruction(&W::LocalGet(L_MID));
            f.instruction(&W::I32Const(4));
            f.instruction(&W::I32Mul);
            f.instruction(&W::LocalTee(L_V));
            f.instruction(&W::I32Load(MemArg { offset: bucket_off, align: 2, memory_index: 0 }));
            f.instruction(&W::LocalSet(L_LO));
            f.instruction(&W::LocalGet(L_V));
            f.instruction(&W::I32Load(MemArg { offset: bucket_off + 4, align: 2, memory_index: 0 }));
            f.instruction(&W::LocalSet(L_HI));
        }
        None => {
            // lo = 0; hi = n.
            f.instruction(&W::I32Const(0));
            f.instruction(&W::LocalSet(L_LO));
            f.instruction(&W::I32Const(n as i32));
            f.instruction(&W::LocalSet(L_HI));
        }
    }
    f.instruction(&W::Loop(BlockType::Empty));

    // if lo >= hi { break to $done }  (unsigned; lo/hi are small non-negative counts).
    f.instruction(&W::LocalGet(L_LO));
    f.instruction(&W::LocalGet(L_HI));
    f.instruction(&W::I32GeU);
    f.instruction(&W::BrIf(1)); // -> $done (out of the loop)

    // mid = (lo + hi) >> 1.
    f.instruction(&W::LocalGet(L_LO));
    f.instruction(&W::LocalGet(L_HI));
    f.instruction(&W::I32Add);
    f.instruction(&W::I32Const(1));
    f.instruction(&W::I32ShrU);
    f.instruction(&W::LocalSet(L_MID));

    // v = addr_table[mid]  (load u32 at addr_table_off + mid*4).
    f.instruction(&W::LocalGet(L_MID));
    f.instruction(&W::I32Const(4));
    f.instruction(&W::I32Mul);
    f.instruction(&W::I32Load(MemArg { offset: addr_table_off, align: 2, memory_index: 0 }));
    f.instruction(&W::LocalSet(L_V));

    // if v == target { [trace if in range]; call_indirect table[mid]; return }
    f.instruction(&W::LocalGet(L_V));
    f.instruction(&W::LocalGet(P_TARGET));
    f.instruction(&W::I32Eq);
    f.instruction(&W::If(BlockType::Empty));
    // Diagnostic: log resolved indirect targets in the configured range (see
    // `trace_indirect_range`). The target is passed to the `svc` handler as its
    // selector; because guest addresses have bit 31 set, the handler treats it as a
    // trace marker and logs it with the live registers (r0 = `this`, lr = caller).
    if let Some((lo, hi)) = trace_indirect_range() {
        f.instruction(&W::LocalGet(P_TARGET));
        f.instruction(&W::I32Const(lo as i32));
        f.instruction(&W::I32GeU);
        f.instruction(&W::LocalGet(P_TARGET));
        f.instruction(&W::I32Const(hi as i32));
        f.instruction(&W::I32LeU);
        f.instruction(&W::I32And);
        and_armed(&mut f);
        f.instruction(&W::If(BlockType::Empty));
        f.instruction(&W::LocalGet(P_TARGET));
        f.instruction(&W::Call(SVC_FUNC));
        f.instruction(&W::End);
    }
    f.instruction(&W::LocalGet(L_MID));
    f.instruction(&call(0));
    f.instruction(&W::Return);
    f.instruction(&W::End);

    // else narrow the range: if v < target { lo = mid + 1 } else { hi = mid }.
    f.instruction(&W::LocalGet(L_V));
    f.instruction(&W::LocalGet(P_TARGET));
    f.instruction(&W::I32LtU);
    f.instruction(&W::If(BlockType::Empty));
    f.instruction(&W::LocalGet(L_MID));
    f.instruction(&W::I32Const(1));
    f.instruction(&W::I32Add);
    f.instruction(&W::LocalSet(L_LO));
    f.instruction(&W::Else);
    f.instruction(&W::LocalGet(L_MID));
    f.instruction(&W::LocalSet(L_HI));
    f.instruction(&W::End);

    f.instruction(&W::Br(0)); // continue $loop
    f.instruction(&W::End); // loop
    f.instruction(&W::End); // block $done

    // Not one of the main module's functions. Code found at run time is in the RUNTIME ENTRY
    // TABLE (see `RUNTIME_ENTRY_PAIRS`): probe it from the target's hash until its key or an
    // empty pair. A slot found there is called only once THIS instance's table holds it -
    // another instance may have made the entry, and installing it here is the host's.
    //
    //   h = hash(target)
    //   block $slow { loop $probe {
    //     v = key[h]
    //     if v == target { mid = slot[h]; if mid < table.size && table[mid] != null { call mid } ; br $slow }
    //     br_if $slow (v == 0)
    //     h = (h + 1) & mask; br $probe } }
    let pair = |f: &mut Body, offset: u64| {
        f.instruction(&W::LocalGet(L_LO));
        f.instruction(&W::I32Const(3));
        f.instruction(&W::I32Shl);
        f.instruction(&W::I32Load(MemArg { offset: runtime_off + offset, align: 2, memory_index: 0 }));
    };
    f.instruction(&W::LocalGet(P_TARGET));
    f.instruction(&W::I32Const(1));
    f.instruction(&W::I32ShrU);
    f.instruction(&W::I32Const(0x9E37_79B1_u32 as i32));
    f.instruction(&W::I32Mul);
    f.instruction(&W::I32Const((32 - RUNTIME_ENTRY_PAIRS.trailing_zeros()) as i32));
    f.instruction(&W::I32ShrU);
    f.instruction(&W::LocalSet(L_LO));
    f.instruction(&W::Block(BlockType::Empty)); // $slow
    f.instruction(&W::Loop(BlockType::Empty)); // $probe
    pair(&mut f, 0);
    f.instruction(&W::LocalTee(L_V));
    f.instruction(&W::LocalGet(P_TARGET));
    f.instruction(&W::I32Eq);
    f.instruction(&W::If(BlockType::Empty));
    pair(&mut f, 4);
    f.instruction(&W::LocalTee(L_MID));
    f.instruction(&W::TableSize(0));
    f.instruction(&W::I32LtU);
    f.instruction(&W::If(BlockType::Empty));
    f.instruction(&W::LocalGet(L_MID));
    f.instruction(&W::TableGet(0));
    f.instruction(&W::RefIsNull);
    f.instruction(&W::I32Eqz);
    f.instruction(&W::If(BlockType::Empty));
    f.instruction(&W::LocalGet(L_MID));
    f.instruction(&call(0));
    f.instruction(&W::Return);
    f.instruction(&W::End);
    f.instruction(&W::End);
    f.instruction(&W::Br(2)); // -> $slow
    f.instruction(&W::End);
    f.instruction(&W::LocalGet(L_V));
    f.instruction(&W::I32Eqz);
    f.instruction(&W::BrIf(1)); // -> $slow
    f.instruction(&W::LocalGet(L_LO));
    f.instruction(&W::I32Const(1));
    f.instruction(&W::I32Add);
    f.instruction(&W::I32Const((RUNTIME_ENTRY_PAIRS - 1) as i32));
    f.instruction(&W::I32And);
    f.instruction(&W::LocalSet(L_LO));
    f.instruction(&W::Br(0)); // continue $probe
    f.instruction(&W::End); // loop
    f.instruction(&W::End); // block $slow

    // New code, or code this instance has not installed: the host translates or installs it
    // and says which slot it is in. The target goes as the guest branched to it.
    f.instruction(&W::LocalGet(L_ORIG));
    f.instruction(&W::LocalGet(P_CALLER));
    f.instruction(&W::Call(DISPATCH_MISS_FUNC));
    f.instruction(&call(0));
    f.instruction(&W::End); // function body
    f.into_function([(5, ValType::I32)])
}

/// Emit one guest function as a wasm function: a dispatch loop over its blocks.
fn emit_func(
    func: &Func,
    func_index: &BTreeMap<u32, u32>,
    base: u32,
    inline: &InlineImports,
    // Accumulates this function's contribution to the module's `Expansion`.
    expansion: &mut Expansion,
) -> Function {
    // PASS ONE emits the function with the register file on its globals, and models what
    // promoting it into locals would be worth (see `crate::promote`). When this build
    // does not promote, that body IS the answer and the model is only a report.
    let mut f = emit_func_body(func, func_index, base, inline, None);
    expansion.arm_instructions += func.blocks.iter().map(|b| u64::from(b.arm_count)).sum::<u64>();
    expansion.promotion.add(&f.promotion.model);

    // PASS TWO re-emits it with the plan pass one produced. Two passes rather than one
    // because whether a register pays its promotion back depends on how many times the
    // EMITTED stream touches it in a run, which is not knowable until the stream exists -
    // and the run boundaries are identical between the passes, because promotion only
    // substitutes and inserts operators, never control flow.
    let mut promoted_locals = 0;
    if promote_registers() && !f.promotion.plan.is_empty() {
        let plan = std::mem::take(&mut f.promotion.plan);
        promoted_locals = crate::promote::Cache::LOCALS;
        let cache =
            crate::promote::Cache::new(plan, promotion_local_base()).with_poison(promote_poison());
        f = emit_func_body(func, func_index, base, inline, Some(cache));
    }

    expansion.emitted_ops += f.billed;
    expansion.core_state_ops += f.core_state;
    expansion.unbilled_ops += f.unbilled;
    expansion.unbilled_work_ops += f.unbilled_work;
    expansion.unbilled_dirty_ops += f.unbilled_dirty;
    expansion.dirty_marks += f.dirty_marks;
    expansion.dirty_marks_elided += f.dirty_marks_elided;
    expansion.dirty_sp_stores += f.dirty_sp_stores;
    expansion.work_flushes += f.flushes;
    for k in 0..StmtKind::COUNT {
        expansion.by_stmt[k].0 += f.stmt_ops[k];
        expansion.by_stmt[k].1 += f.stmt_count[k];
    }
    for m in 0..16 {
        expansion.flags_add_live[m] += f.flags_add_live[m];
    }
    expansion.flags_add_const_cin += f.flags_add_const_cin;
    expansion.blocks += f.blocks;
    expansion.fallthrough_blocks += f.fallthrough_blocks;
    expansion.dispatch_reentries += f.dispatch_reentries;
    expansion.structured_funcs += f.structured_funcs;
    expansion.dispatch_funcs += f.dispatch_funcs;
    expansion.neon_cache_gathers += f.nq_gathers;
    expansion.neon_cache_writebacks += f.nq_writebacks;
    expansion.neon_cache_hits += f.nq_hits;
    f.into_function(func_locals(promoted_locals))
}

/// The locals a guest function declares: `$bb` plus the i32 scratch temps used by flag
/// computation, one i64 scratch (double-register split/merge), three v128 scratches (NEON
/// quad staging), the optional CSR-guard snapshot, and finally - when this build promotes
/// the register file - one i32 per core global.
///
/// The promoted group goes LAST so every existing local index is unchanged, which is what
/// lets an unpromoted build stay byte-identical.
fn func_locals(promoted: u32) -> Vec<(u32, ValType)> {
    // Three v128 scratches, then the eight low-bank NEON cache quads (`L_NQ0`..).
    let mut locals =
        vec![(L_I32_COUNT, ValType::I32), (1, ValType::I64), (3 + NQ_COUNT, ValType::V128)];
    if guard_reg().is_some() {
        locals.push((1, ValType::I32)); // L_GUARD: pre-call snapshot for the CSR guard
    }
    if promoted > 0 {
        locals.push((promoted, ValType::I32));
    }
    locals
}

/// First local index of the promoted register file - just past every scratch local.
fn promotion_local_base() -> u32 {
    if guard_reg().is_some() {
        L_GUARD + 1
    } else {
        L_NQ0 + NQ_COUNT
    }
}

thread_local! {
    /// Per-thread override of the register-promotion decision, or `None` for "consult
    /// the environment". Thread-local rather than a `OnceLock` for the same reason
    /// [`set_fuel_interval`] is: a TEST has to emit both arms in one process, and a
    /// process-wide latch would let whichever arm ran first decide for both.
    static PROMOTE_REGS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Per-thread override of the flag carry/overflow forms - see [`set_flags_wide_c`].
    static FLAGS_WIDE_C: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Per-thread override of the dispatch ablation - see [`set_dispatch_all`].
    static DISPATCH_ALL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Per-thread override of the guest-address name section - see [`set_wasm_names`].
    static WASM_NAMES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Per-thread override of the low-bank NEON cache - see [`set_neon_cache`].
    static NEON_CACHE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Per-thread override of guest-PC tracking - see [`set_track_pc`].
    static TRACK_PC: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// See [`set_guest_prof`].
    static GUEST_PROF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The layout offset of worker 0's preempt word for the module being emitted - see
    /// `emit_prof_mark`. Set by `emit_module` once the mirror block is placed.
    static PROF_PREEMPT_BASE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    /// Per-thread override of the block-trace ranges - see [`set_trace_blocks`].
    static TRACE_BLOCKS: std::cell::RefCell<Option<Vec<(u32, u32)>>> =
        const { std::cell::RefCell::new(None) };
    /// Per-thread override of the tail-call form - see [`set_tail_calls`].
    static TAIL_CALLS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// >>> A CALL THAT IS IMMEDIATELY FOLLOWED BY A RETURN IS EMITTED AS A WASM TAIL CALL.
///
/// A guest tail jump - `bx rN`, `ldr pc, [..]`, `mov pc, rN`, or a `b` to another function -
/// was lowered as "call the target, then return", which is the same thing except that the
/// wasm stack keeps our frame until the callee returns. Code that never returns through such
/// a chain grows the stack without bound: an INTERPRETER whose every opcode handler ends by
/// jumping to the next one's address is exactly that, one frame (two, with the dispatcher)
/// per guest instruction it interprets, and a loop of a million turns overflows. A tail call
/// replaces our frame instead.
///
/// It also fixes the conditional form. `bxne r3` was `if ne { call }; return if ne` - and the
/// second test reads the flags AFTER the callee ran, so a callee that cleared Z sent us on
/// into the next instruction of a function the device had already left.
///
/// ON by default; `VITASLOP_TAIL_CALLS=0` is the arm that restores call-then-return.
pub fn tail_calls() -> bool {
    use std::sync::OnceLock;
    static FROM_ENV: OnceLock<bool> = OnceLock::new();
    TAIL_CALLS.with(|c| c.get()).unwrap_or_else(|| {
        *FROM_ENV.get_or_init(|| std::env::var("VITASLOP_TAIL_CALLS").map(|v| v.trim() != "0").unwrap_or(true))
    })
}

/// Choose the tail-call form for modules emitted on this thread, overriding the knob above.
pub fn set_tail_calls(on: bool) {
    TAIL_CALLS.with(|c| c.set(Some(on)));
}

/// Whether emitted modules hold the low NEON bank in locals across a run of vector
/// statements (see [`NqState`]). ON by default; `VITASLOP_NEON_CACHE=0` is the A/B arm
/// that restores the per-operand gather and scatter, and the arm the execution test
/// compares against.
pub fn neon_cache() -> bool {
    use std::sync::OnceLock;
    static FROM_ENV: OnceLock<bool> = OnceLock::new();
    NEON_CACHE.with(|c| c.get()).unwrap_or_else(|| {
        *FROM_ENV.get_or_init(|| {
            std::env::var("VITASLOP_NEON_CACHE").map(|v| v.trim() != "0").unwrap_or(true)
        })
    })
}

/// Choose whether emitted modules use the low-bank NEON cache, overriding the knob above
/// for this thread - the only way a test can build both arms in one process.
pub fn set_neon_cache(on: bool) {
    NEON_CACHE.with(|c| c.set(Some(on)));
}

/// `VITASLOP_PROMOTE_REGS=1` - hold the ARM register file in wasm LOCALS along each
/// straight-line run instead of reading and writing its globals every time.
///
/// # Why it is a knob and not simply the default
/// It cannot be measured by anything this project usually measures. Promotion does not
/// remove operators, it adds a few, so `fuel` and the code-expansion factor are blind to
/// it; the guest clock is billed in ARM instructions, which it does not touch at all. Only
/// wall-clock on the browser can price it, and that measurement needs both arms of the
/// same build. See [`crate::promote`] for the policy and for what it is worth.
pub fn promote_registers() -> bool {
    use std::sync::OnceLock;
    static FROM_ENV: OnceLock<bool> = OnceLock::new();
    PROMOTE_REGS.with(|c| c.get()).unwrap_or_else(|| {
        *FROM_ENV.get_or_init(|| {
            std::env::var("VITASLOP_PROMOTE_REGS").map(|v| v.trim() != "0").unwrap_or(false)
        })
    })
}

/// Choose whether emitted modules promote the register file, overriding the knob above
/// for this thread. The browser has no environment, so this is the only way it can ask.
pub fn set_promote_registers(on: bool) {
    PROMOTE_REGS.with(|c| c.set(Some(on)));
}

/// Every emit setting this thread will transpile under, RESOLVED (a knob left unset reads as
/// the value its default gives), as one string. The browser's transpile cache names a stored
/// module by the BUILD it came from plus this (see vitaslop-web's README): the same build
/// transpiling the same title under an equal fingerprint emits the same bytes, and a run with
/// an instrumentation knob (the guest profiler, the block tracer) never gets a module built
/// without it. A setting added to this file must be added here too.
pub fn codegen_fingerprint() -> String {
    use std::fmt::Write;
    let mut s = format!(
        "dirty{};runmarks{};names{};pc{};prof{};fuel{};widec{};dispatchall{};shared{};smp{};neon{};promote{};fexports{}",
        u8::from(dirty_tracking()),
        u8::from(dirty_run_marks()),
        u8::from(emit_wasm_names()),
        u8::from(track_pc()),
        u8::from(guest_prof()),
        fuel_interval(),
        u8::from(flags_wide_c()),
        u8::from(dispatch_all()),
        u8::from(shared_host_memory()),
        u8::from(smp()),
        u8::from(neon_cache()),
        u8::from(promote_registers()),
        u8::from(function_exports()),
    );
    if !tail_calls() {
        s.push_str(";tail0");
    }
    if !nonlocal_returns() {
        s.push_str(";nonlocal0");
    }
    let blocks = trace_blocks_ranges();
    if !blocks.is_empty() {
        let _ = write!(s, ";trace{blocks:x?}");
    }
    for name in EMIT_KNOBS_OVERRIDABLE {
        if let Ok(v) = emit_var(name) {
            let _ = write!(s, ";{name}={v}");
        }
    }
    s
}

/// >>> THE EMIT SETTINGS OF ONE THREAD, TAKEN SO ANOTHER THREAD CAN EMIT UNDER THEM.
///
/// Every setting above is thread-local, because a test binary emits several modules at once.
/// Code found at RUN time (see `crate::transpile_side`) is emitted on whichever thread reached
/// it - a guest worker, which never had the transpile thread's settings applied - and a side
/// module emitted under different settings than its main module would disagree with it about
/// the very layout they share. So the host takes these where it applied the main module's
/// settings and applies them on the thread that emits a side module.
///
/// The RAW cells are copied, not their resolved values: a cell left unset still reads the
/// environment there, which on the desktop is the same process-wide environment, and in the
/// browser is no environment on either thread.
#[derive(Clone, Debug, Default)]
pub struct EmitSettings {
    dirty_tracking: u8,
    dirty_run_marks: u8,
    dirty_mark_test: u8,
    knobs: Vec<(String, String)>,
    fuel_interval: u32,
    shared_host_memory: bool,
    smp: bool,
    function_exports: bool,
    promote: Option<bool>,
    wide_c: Option<bool>,
    dispatch_all: Option<bool>,
    names: Option<bool>,
    neon_cache: Option<bool>,
    track_pc: Option<bool>,
    guest_prof: bool,
    trace_blocks: Option<Vec<(u32, u32)>>,
    tail_calls: Option<bool>,
    nonlocal_returns: Option<bool>,
}

impl EmitSettings {
    /// This thread's settings, as they stand.
    pub fn capture() -> EmitSettings {
        let mut knobs: Vec<(String, String)> =
            EMIT_KNOBS.with(|m| m.borrow().iter().map(|(k, v)| (k.clone(), v.clone())).collect());
        knobs.sort();
        EmitSettings {
            dirty_tracking: DIRTY_TRACKING.with(|c| c.get()),
            dirty_run_marks: DIRTY_RUN_MARKS.with(|c| c.get()),
            dirty_mark_test: DIRTY_MARK_TEST.with(|c| c.get()),
            knobs,
            fuel_interval: FUEL_INTERVAL.with(|c| c.get()),
            shared_host_memory: SHARED_HOST_MEMORY.with(|c| c.get()),
            smp: SMP.with(|c| c.get()),
            function_exports: FUNCTION_EXPORTS.with(|c| c.get()),
            promote: PROMOTE_REGS.with(|c| c.get()),
            wide_c: FLAGS_WIDE_C.with(|c| c.get()),
            dispatch_all: DISPATCH_ALL.with(|c| c.get()),
            names: WASM_NAMES.with(|c| c.get()),
            neon_cache: NEON_CACHE.with(|c| c.get()),
            track_pc: TRACK_PC.with(|c| c.get()),
            guest_prof: GUEST_PROF.with(|c| c.get()),
            trace_blocks: TRACE_BLOCKS.with(|c| c.borrow().clone()),
            tail_calls: TAIL_CALLS.with(|c| c.get()),
            nonlocal_returns: NONLOCAL_RETURNS.with(|c| c.get()),
        }
    }

    /// Make these this thread's settings.
    pub fn apply(&self) {
        DIRTY_TRACKING.with(|c| c.set(self.dirty_tracking));
        DIRTY_RUN_MARKS.with(|c| c.set(self.dirty_run_marks));
        DIRTY_MARK_TEST.with(|c| c.set(self.dirty_mark_test));
        EMIT_KNOBS.with(|m| m.borrow_mut().clear());
        for (k, v) in &self.knobs {
            set_emit_knob(k, v);
        }
        FUEL_INTERVAL.with(|c| c.set(self.fuel_interval));
        SHARED_HOST_MEMORY.with(|c| c.set(self.shared_host_memory));
        SMP.with(|c| c.set(self.smp));
        FUNCTION_EXPORTS.with(|c| c.set(self.function_exports));
        PROMOTE_REGS.with(|c| c.set(self.promote));
        FLAGS_WIDE_C.with(|c| c.set(self.wide_c));
        DISPATCH_ALL.with(|c| c.set(self.dispatch_all));
        WASM_NAMES.with(|c| c.set(self.names));
        NEON_CACHE.with(|c| c.set(self.neon_cache));
        TRACK_PC.with(|c| c.set(self.track_pc));
        GUEST_PROF.with(|c| c.set(self.guest_prof));
        TRACE_BLOCKS.with(|c| *c.borrow_mut() = self.trace_blocks.clone());
        TAIL_CALLS.with(|c| c.set(self.tail_calls));
        NONLOCAL_RETURNS.with(|c| c.set(self.nonlocal_returns));
    }
}

/// `VITASLOP_PROMOTE_POISON=<n>` - the FALSIFIER for register promotion. While a
/// register is held in its local, store this constant into its global, so a read that
/// should have gone to the local returns something impossible rather than merely stale.
/// Run the title in two poison builds and compare them WITH EACH OTHER - see
/// [`crate::promote::Cache::with_poison`].
fn promote_poison() -> Option<i32> {
    use std::sync::OnceLock;
    static CELL: OnceLock<Option<i32>> = OnceLock::new();
    *CELL.get_or_init(|| {
        std::env::var("VITASLOP_PROMOTE_POISON").ok().and_then(|s| s.trim().parse().ok())
    })
}

/// Emit one guest function's body once, with the register file either on its globals
/// (`cache` is `None`) or held in locals along each straight-line run.
fn emit_func_body(
    func: &Func,
    func_index: &BTreeMap<u32, u32>,
    base: u32,
    inline: &InlineImports,
    cache: Option<crate::promote::Cache>,
) -> Body {
    let mut f = Body::with_promotion(cache);

    // A stub for an un-liftable function: trap if ever executed.
    if func.stub {
        f.instruction(&W::Unreachable);
        f.instruction(&W::End);
        return f;
    }

    emit_prof_mark(&mut f, func.addr);

    // Diagnostic entry tracer (opt-in): announce this function's entry to the host
    // `svc` handler, which logs the address and incoming argument registers. Emitted
    // before any block so it fires exactly once per call, on entry (see `trace_funcs`).
    // Honours `arm_at_frame`: a function on an engine's hot path (a resource request, an
    // allocator) is entered thousands of times during boot, so an ungated trace of one
    // buries the frames actually being asked about.
    if trace_funcs().contains(&func.addr) {
        f.instruction(&W::I32Const(1));
        and_armed(&mut f);
        f.instruction(&W::If(BlockType::Empty));
        f.instruction(&W::I32Const(func.addr as i32));
        f.instruction(&W::Call(SVC_FUNC));
        f.instruction(&W::End);
    }

    // Diagnostic forced return (opt-in): set r0 to the configured value and return before
    // running the body, so a readiness/predicate function can be pinned to test downstream.
    if let Some(&val) = force_ret().get(&func.addr) {
        f.instruction(&W::I32Const(val as i32));
        f.instruction(&W::GlobalSet(abi::reg_global(0)));
        f.instruction(&W::Return);
    }

    let n = func.blocks.len() as u32;

    // Single-block functions need no dispatch machinery.
    if n == 1 {
        emit_block(&mut f, &func.blocks[0], func, func_index, base, inline, 0);
        f.instruction(&W::End);
        return f;
    }

    // Structured where the graph allows (see `structured`); the dispatch loop below otherwise.
    // ...but not a function the guest can recurse through - see `structured::recursive_functions`.
    if structured::structured_cf()
        && !func.recursive
        && let Some(cfg) = structured::analyse(func)
    {
        structured::Emitter::new(&mut f, func, &cfg, func_index, base, inline).emit();
        f.instruction(&W::End); // function body
        f.structured_funcs += 1;
        return f;
    }
    f.dispatch_funcs += 1;

    // Blocks are sorted by address and the dispatch index local starts at 0, so the
    // body would begin at the LOWEST block. A compiler places a function's entry
    // first, but newlib's hand-written routines (strcmp, memcpy) put a shared tail
    // BEFORE the entry - a backward branch makes it a block of this function - and
    // entering there returns garbage from a body that never ran. Start at the entry.
    if let Some(idx) = func.blocks.iter().position(|b| b.addr == func.addr)
        && idx != 0 {
            f.instruction(&W::I32Const(idx as i32));
            f.instruction(&W::LocalSet(L_BB));
        }

    // block $exit ; loop $loop ; block $B{n-1} ... block $B0 ; br_table ...
    f.instruction(&W::Block(BlockType::Empty)); // $exit
    f.instruction(&W::Loop(BlockType::Empty)); // $loop
    for _ in 0..n {
        f.instruction(&W::Block(BlockType::Empty));
    }
    // At the innermost point, $B0 is depth 0 .. $B{n-1} is depth n-1.
    f.instruction(&W::LocalGet(L_BB));
    let targets: Vec<u32> = (0..n).collect();
    f.instruction(&W::BrTable(targets.into(), n /* default -> $loop */));
    // Close $B0 (its body follows), then $B1, ...
    for (k, block) in func.blocks.iter().enumerate() {
        f.instruction(&W::End); // closes $B{k}
        emit_block(&mut f, block, func, func_index, base, inline, n - 1 - k as u32);
    }
    f.instruction(&W::End); // loop
    f.instruction(&W::End); // $exit block
    f.instruction(&W::End); // function body
    f
}

/// Emit one basic block's statements and terminator. `loop_depth` is the wasm
/// branch depth from within this block's code to the enclosing dispatch `loop`.
fn emit_block(
    f: &mut Body,
    block: &Block,
    func: &Func,
    func_index: &BTreeMap<u32, u32>,
    base: u32,
    inline: &InlineImports,
    loop_depth: u32,
) {
    emit_block_body(f, block, func, func_index, base, inline);
    emit_term(f, &block.term, func, base, loop_depth, block.addr);
}

/// One basic block's code up to (not including) its terminator: the clock charge, the
/// statements, and the NEON cache write-back the terminator needs. Shared by the dispatch
/// emitter ([`emit_block`]) and the structured one (`structured`), which differ only in how
/// a terminator reaches the next block.
fn emit_block_body(
    f: &mut Body,
    block: &Block,
    func: &Func,
    func_index: &BTreeMap<u32, u32>,
    base: u32,
    inline: &InlineImports,
) {
    // >>> THE EMULATED CPU CLOCK'S UNIT. Add this block's GUEST INSTRUCTION count to the
    // per-thread counter both engines' schedulers read (`abi::ARM_COUNT_GLOBAL`).
    //
    // Per BLOCK rather than per instruction: `arm_count` is a compile-time constant for
    // the whole block and a block runs to completion or traps, so one add is exact for
    // every path that retires. Four operators per block, and they are UNTOLLED - this is
    // our instrumentation, and billing it as guest work would charge the guest for the
    // clock that measures it (the same rule `Body` already applies to fuel bookkeeping).
    //
    // A block with no guest instructions (a synthesised dispatch or trap block) emits
    // nothing, so the hottest zero-work paths stay byte-identical.
    // The emulated CPU clock's unit. Buffered here and committed by the next flush point
    // in the SAME `i64.add` that commits the operator charge, so it emits NO code of its
    // own - see `Body::flush` and `abi::WORK_GLOBAL`.
    f.blocks += 1;
    if matches!(block.term, Term::Fallthrough) {
        f.fallthrough_blocks += 1;
    }
    f.charge_guest_instructions(block.arm_count);
    // Diagnostic guest-PC tracking (opt-in): record this block's start address before
    // running it, so a trap's register dump can name the faulting instruction.
    if track_pc() {
        f.instruction(&W::I32Const(block.addr as i32));
        f.instruction(&W::GlobalSet(GUEST_PC_GLOBAL));
    }
    // Diagnostic per-block execution trace (opt-in): announce this block's entry to the
    // host `svc` handler in execution order (see `trace_blocks_ranges`).
    if trace_blocks_ranges()
        .iter()
        .any(|&(lo, hi)| block.addr >= lo && block.addr <= hi)
    {
        // Honours `arm_at_frame`, exactly as the function tracer does. Without the gate the
        // only affordable range is one function, because a range wide enough to show a CALL
        // CHAIN prints from boot and buries the twenty frames the question is about. Armed,
        // a whole subsystem's address span over ten frames is a small file - which is the
        // difference between climbing a call chain one four-minute run per level and reading
        // it in one.
        f.instruction(&W::I32Const(1));
        and_armed(&mut *f);
        f.instruction(&W::If(BlockType::Empty));
        f.instruction(&W::I32Const(block.addr as i32));
        f.instruction(&W::Call(SVC_FUNC));
        f.instruction(&W::End);
    }
    // Nothing here charges the software fuel counter: `Body` does it, per operator, as
    // the block below is emitted (see [`emit_fuel_check`]). The CHECK is what is placed
    // by hand, and only on back edges.
    // Which stores in this block a neighbour's mark already covers. Computed over the
    // whole block up front because the decision for a statement depends on the ones BEFORE
    // it, which `emit_stmt` cannot see from inside.
    let dirty_covered = plan_dirty_run(f, &block.stmts);
    let tail_at = tail_call_at(block);
    for (i, stmt) in block.stmts.iter().enumerate() {
        // The low-bank NEON cache (see `NqState`) lives across a run of statements that
        // reach low-bank state only through the cache-aware accessors: the vector ops, a
        // double-register load/store, and the core-register statements (which touch no
        // VFP state at all). Anything else - a scalar VFP op or single-register memory op
        // (both address the `s` globals directly), a call, an import, a system call, a
        // predicated guard - first gets the globals made current and runs uncached.
        let cacheable = neon_run_member(stmt);
        if !cacheable {
            nq_flush(f);
            f.nq_enabled = false;
        } else if f.nq_allowed && !f.nq_enabled {
            // A run begins here: decide which quads it is worth holding.
            f.nq_allow = plan_neon_run(&block.stmts[i..]);
            f.nq_enabled = true;
        }
        f.dirty_covered = dirty_covered[i];
        f.tail_next = tail_at == Some(i);
        emit_stmt(f, stmt, func_index, base, inline, func.addr);
        f.tail_next = false;
        f.dirty_covered = false;
    }
    // The terminator can leave the block, the function or the thread: the globals are the
    // state it hands on.
    nq_flush(f);
    f.nq_enabled = false;
}

/// The index of `block`'s statement that is a call the block returns straight after - so it
/// is emitted as a wasm tail call (see [`tail_calls`]) - or `None`.
///
/// A call is in tail position when it is the last statement and the block then returns,
/// either unconditionally or under the very condition the call itself ran under (the guarded
/// form of a conditional `bx`). Under any other condition the return may not happen, and the
/// code after the call is still live.
fn tail_call_at(block: &Block) -> Option<usize> {
    if !tail_calls() {
        return None;
    }
    let last = block.stmts.len().checked_sub(1)?;
    let is_call = |s: &Stmt| matches!(s, Stmt::Call { .. } | Stmt::CallIndirect { .. });
    match (&block.term, &block.stmts[last]) {
        (Term::Return, s) if is_call(s) => Some(last),
        (Term::Return, Stmt::Guard(_, body)) if body.last().is_some_and(is_call) => Some(last),
        (Term::ReturnIf { cond }, Stmt::Guard(c, body)) if c == cond && body.last().is_some_and(is_call) => Some(last),
        _ => None,
    }
}

thread_local! {
    /// The wasm function index of the dispatcher for the module being emitted on this thread,
    /// when it is not this module's own last function - a SIDE module imports it from the
    /// main module (see [`emit_side_module`]).
    static SIDE_DISPATCH: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The dispatcher's function index: the main module defines it after every guest function; a
/// side module imports it.
fn dispatch_func(func_index: &BTreeMap<u32, u32>) -> u32 {
    SIDE_DISPATCH.with(|c| c.get()).unwrap_or(IMPORT_FUNCS + func_index.len() as u32)
}

/// Re-dispatch to the block at `target` address: set `$bb`, branch to the loop.
/// `extra` accounts for any `if`/`block` frames open between here and the loop. `from`
/// is the address of the block doing the branching, which is what makes a back edge
/// recognisable (see [`emit_fuel_check`]).
///
/// The fuel check goes FIRST and is self-contained (`if`..`end` closes before the
/// branch), so it cannot disturb `loop_depth + extra`.
fn goto(f: &mut Body, func: &Func, target: u32, loop_depth: u32, extra: u32, from: u32) {
    if target <= from {
        emit_fuel_check(f);
    }
    let idx = func
        .block_index(target)
        .unwrap_or_else(|| {
            // Name the blocks that DO exist. Without them this says only that something
            // does not fit, and the first question - "is the target just outside this
            // function, or is the function nonsense?" - needs the answer inline.
            let blocks: Vec<String> =
                func.blocks.iter().take(12).map(|b| format!("{:#x}", b.addr)).collect();
            panic!(
                "branch target {target:#x} is not a block in f_{:x} ({} block(s): {}{})",
                func.addr,
                func.blocks.len(),
                blocks.join(" "),
                if func.blocks.len() > 12 { " ..." } else { "" }
            )
        })
        as i32;
    f.instruction(&W::I32Const(idx));
    f.instruction(&W::LocalSet(L_BB));
    f.instruction(&W::Br(loop_depth + extra));
    f.dispatch_reentries += 1;
}

fn emit_term(f: &mut Body, term: &Term, func: &Func, base: u32, loop_depth: u32, from: u32) {
    match term {
        // Flow into the next block's code - the one transfer that costs nothing.
        //
        // >>> `VITASLOP_DISPATCH_ALL=1` IS THE ABLATION ARM THAT PRICES THE DISPATCH.
        // It routes the fallthrough through the dispatch loop as well, turning the 21.7%
        // of blocks that reach their successor as straight-line code into indirect branches
        // like every other transfer. That is a controlled +31% of dispatch re-entries on
        // the REAL workload - which is how to price an indirect branch without a synthetic
        // benchmark, and without first building the structured-control-flow emitter that
        // would be the way to go the other way. Read the result per GUEST INSTRUCTION: the
        // arm shifts preemption, so the two arms do not sit at the same point in a race.
        Term::Fallthrough => {
            if dispatch_all()
                && let Some(next) = func
                    .block_index(from)
                    .and_then(|i| func.blocks.get(i + 1))
                    .map(|b| b.addr)
                {
                    goto(f, func, next, loop_depth, 0, from);
                }
        }
        Term::Return => {
            emit_return(f, sets_ret(func, from));
        }
        // Return when the condition holds; otherwise this is a fall-through (see above).
        Term::ReturnIf { cond } => {
            emit_cond(f, *cond);
            f.instruction(&W::If(BlockType::Empty));
            emit_return(f, sets_ret(func, from));
            f.instruction(&W::End);
            if dispatch_all()
                && let Some(next) = func
                    .block_index(from)
                    .and_then(|i| func.blocks.get(i + 1))
                    .map(|b| b.addr)
                {
                    goto(f, func, next, loop_depth, 0, from);
                }
        }
        // A `Halt` is a block that ran off the end of decoded code - almost always the
        // boundary just before an instruction the decoder could not lift. Normally it
        // returns (letting the rest of the program run, at the risk of an incomplete
        // function silently corrupting state downstream); with `VITASLOP_TRAP_HALT` it
        // traps instead, so the first undecoded-op cutoff actually reached at runtime
        // faults loudly with a backtrace (pair with `VITASLOP_TRACK_PC`/`_WASM_NAMES`).
        Term::Halt => {
            if trap_halt() {
                f.instruction(&W::Unreachable);
            } else {
                emit_return(f, sets_ret(func, from));
            }
        }
        Term::Unreachable => {
            f.instruction(&W::Unreachable);
        }
        Term::Jump(target) => {
            goto(f, func, *target, loop_depth, 0, from);
        }
        // Computed jump-table dispatch. A `br_table` on the guest index selects one
        // of `n` landing pads; each sets `$bb` to the target block and re-enters the
        // dispatch loop. This is the wasm-native jump table: one `br_table` (plus
        // the loop's own dispatch `br_table`), no memory load, no linear compare
        // chain. The pads are `n+1` nested blocks - `T_0..T_{n-1}` plus an outer
        // `default` - so that `br_table` index `v` exits exactly `v` frames to land
        // after `T_v`'s `end`. From the pad for target `i`, `n - i` switch frames
        // are still open, so the branch back to the loop is `loop_depth + (n - i)`.
        Term::Switch { index, targets, default } => {
            let n = targets.len() as u32;
            for _ in 0..=n {
                f.instruction(&W::Block(BlockType::Empty));
            }
            emit_value(f, index, base);
            let table: Vec<u32> = (0..n).collect();
            f.instruction(&W::BrTable(table.into(), n /* default -> outer block */));
            for (i, &target) in targets.iter().enumerate() {
                f.instruction(&W::End); // closes T_i
                let idx = func.block_index(target).unwrap_or_else(|| {
                    panic!("switch target {target:#x} is not a block in f_{:x}", func.addr)
                }) as i32;
                // A switch arm is a dispatch-loop re-entry like any other, so a backward
                // one is a back edge and needs its fuel point. This pad open-codes what
                // `goto` does (its branch depth counts the switch frames), so it has to
                // repeat the check rather than inherit it.
                if target <= from {
                    emit_fuel_check(f);
                }
                f.instruction(&W::I32Const(idx));
                f.instruction(&W::LocalSet(L_BB));
                f.instruction(&W::Br(loop_depth + n - i as u32));
                f.dispatch_reentries += 1;
            }
            f.instruction(&W::End); // closes the default (outer) block
            match default {
                // The range check already routed out-of-range indices away, so this
                // is faithful when known and unreachable in practice.
                Some(d) => goto(f, func, *d, loop_depth, 0, from),
                None => {
                    f.instruction(&W::Unreachable);
                }
            }
        }
        Term::Branch { cond, taken } => {
            emit_cond(f, *cond);
            f.instruction(&W::If(BlockType::Empty));
            goto(f, func, *taken, loop_depth, 1, from); // +1 for the `if` frame
            f.instruction(&W::End);
        }
        Term::BranchZero { reg, nonzero, taken } => {
            f.instruction(&W::GlobalGet(abi::reg_global(*reg as usize)));
            f.instruction(&W::I32Eqz); // reg == 0
            if *nonzero {
                f.instruction(&W::I32Eqz); // reg != 0
            }
            f.instruction(&W::If(BlockType::Empty));
            goto(f, func, *taken, loop_depth, 1, from);
            f.instruction(&W::End);
        }
    }
}

/// Push a 0/1 i32 for `cond` computed from the flag globals.
fn emit_cond(f: &mut Body, cond: ConditionCode) {
    use ConditionCode::*;
    fn get(f: &mut Body, flag: abi::Flag) {
        f.instruction(&W::GlobalGet(abi::flag_global(flag)));
    }
    fn eqz(f: &mut Body) {
        f.instruction(&W::I32Eqz);
    }
    match cond {
        EQ => get(f, abi::Flag::Z),
        NE => { get(f, abi::Flag::Z); eqz(f); }
        HS => get(f, abi::Flag::C),
        LO => { get(f, abi::Flag::C); eqz(f); }
        MI => get(f, abi::Flag::N),
        PL => { get(f, abi::Flag::N); eqz(f); }
        VS => get(f, abi::Flag::V),
        VC => { get(f, abi::Flag::V); eqz(f); }
        HI => {
            // C && !Z
            get(f, abi::Flag::C);
            get(f, abi::Flag::Z);
            eqz(f);
            f.instruction(&W::I32And);
        }
        LS => {
            // !C || Z  ==  !(C && !Z)
            get(f, abi::Flag::C);
            get(f, abi::Flag::Z);
            eqz(f);
            f.instruction(&W::I32And);
            eqz(f);
        }
        GE => { get(f, abi::Flag::N); get(f, abi::Flag::V); f.instruction(&W::I32Eq); }
        LT => { get(f, abi::Flag::N); get(f, abi::Flag::V); f.instruction(&W::I32Ne); }
        GT => {
            // !Z && (N == V)
            get(f, abi::Flag::N);
            get(f, abi::Flag::V);
            f.instruction(&W::I32Eq);
            get(f, abi::Flag::Z);
            eqz(f);
            f.instruction(&W::I32And);
        }
        LE => {
            // Z || (N != V)
            get(f, abi::Flag::N);
            get(f, abi::Flag::V);
            f.instruction(&W::I32Ne);
            get(f, abi::Flag::Z);
            f.instruction(&W::I32Or);
        }
        AL => { f.instruction(&W::I32Const(1)); }
    }
}

/// Emit the read-watchpoint trap check. Precondition: the load's memory offset (guest
/// addr - base) is in `L_T0` and the loaded value is on top of the stack. Consumes the
/// value into `L_T1`, traps (`unreachable`) when the offset matches the watched address
/// (and, with `VITASLOP_WATCH_READ_NZ`, the value is non-zero) once more than
/// `VITASLOP_WATCH_READ_SKIP` earlier matches have passed, then leaves the value on the
/// stack. Shared by the integer and VFP-single load paths.
/// `lo <= addr && addr < hi`, from the rebased address in `L_T0`. An equality when the knob
/// named one address, because the parser turns `A` into `A..A+1`.
fn emit_read_watch_range_test(f: &mut Body, w: (u32, u32), base: u32) {
    f.instruction(&W::I32Const(w.0.wrapping_sub(base) as i32));
    f.instruction(&W::LocalGet(L_T0));
    f.instruction(&W::I32LeU);
    f.instruction(&W::LocalGet(L_T0));
    f.instruction(&W::I32Const(w.1.wrapping_sub(base) as i32));
    f.instruction(&W::I32LtU);
    f.instruction(&W::I32And);
}

/// The read watchpoint for a load whose VALUE this emitter cannot put in `L_T1` - a 64-bit
/// VFP/NEON load, whose value is an `i64`. Expects the rebased address in `L_T0` and leaves
/// the loaded value untouched on the stack.
///
/// >>> WITHOUT THIS, A WHOLE CLASS OF READ WAS INVISIBLE. `S(n)` loads and the integer
/// `Value::Load` both carried the check and `D(n)` carried NONE, so a guest walking a byte
/// table with 64-bit loads never trapped - and the watchpoint's silence was then read as "the
/// guest never reads this buffer", which is precisely the conclusion this instrument exists to
/// support. The STORE side has instrumented `D(n)` all along, which is what makes the gap a
/// slip rather than a policy. [[vitaslop-instrument-failure-imitating-its-subject]]
///
/// `VITASLOP_WATCH_READ_NZ` cannot be honoured here - there is no single `i32` to test against
/// zero - so these loads match on ADDRESS alone, the same rule and the same reason as
/// [`warn_watch_store_vector_predicate`] on the store side.
fn emit_read_watch_check_addr_only(f: &mut Body, w: (u32, u32), base: u32) {
    note_watch_read_site();
    emit_read_watch_range_test(f, w, base);
    emit_read_watch_trap(f);
}

fn emit_read_watch_check(f: &mut Body, w: (u32, u32), base: u32) {
    note_watch_read_site();
    f.instruction(&W::LocalSet(L_T1)); // value -> L_T1
    emit_read_watch_range_test(f, w, base);
    if watch_read_nonzero() {
        f.instruction(&W::LocalGet(L_T1));
        f.instruction(&W::I32Eqz);
        f.instruction(&W::I32Eqz);
        f.instruction(&W::I32And);
    }
    if let Some((lo, hi)) = watch_read_pc_exclude() {
        // AND (guest_pc < lo OR guest_pc >= hi): only trap when the reader is OUTSIDE
        // the excluded address window (the known per-frame consumer).
        f.instruction(&W::GlobalGet(GUEST_PC_GLOBAL));
        f.instruction(&W::I32Const(lo as i32));
        f.instruction(&W::I32LtU);
        f.instruction(&W::GlobalGet(GUEST_PC_GLOBAL));
        f.instruction(&W::I32Const(hi as i32));
        f.instruction(&W::I32GeU);
        f.instruction(&W::I32Or);
        f.instruction(&W::I32And);
    }
    emit_read_watch_trap(f);
    f.instruction(&W::LocalGet(L_T1)); // value back on the stack
}

/// Consume the match condition on the stack: bump the counter and trap once past the skip
/// window. Shared by both read-watch forms.
fn emit_read_watch_trap(f: &mut Body) {
    and_armed(f);
    f.instruction(&W::If(BlockType::Empty));
    f.instruction(&W::GlobalGet(WATCH_READ_COUNT_GLOBAL));
    f.instruction(&W::I32Const(1));
    f.instruction(&W::I32Add);
    f.instruction(&W::GlobalSet(WATCH_READ_COUNT_GLOBAL));
    f.instruction(&W::GlobalGet(WATCH_READ_COUNT_GLOBAL));
    f.instruction(&W::I32Const(watch_read_skip() as i32));
    f.instruction(&W::I32GtU);
    f.instruction(&W::If(BlockType::Empty));
    f.instruction(&W::Unreachable);
    f.instruction(&W::End);
    f.instruction(&W::End);
}

/// Snapshot the guarded callee-saved register into [`L_GUARD`] just before a call
/// (no-op unless `VITASLOP_GUARD_REG` is set). See [`guard_reg`].
fn guard_snapshot(f: &mut Body) {
    if let Some(r) = guard_reg() {
        f.instruction(&W::GlobalGet(abi::reg_global(r as usize)));
        f.instruction(&W::LocalSet(L_GUARD));
    }
}

/// After a call returns, trap if the guarded register differs from its pre-call
/// snapshot - the callee failed to preserve it (no-op unless the guard is set).
fn guard_check(f: &mut Body) {
    if let Some(r) = guard_reg() {
        f.instruction(&W::GlobalGet(abi::reg_global(r as usize)));
        f.instruction(&W::LocalGet(L_GUARD));
        f.instruction(&W::I32Ne);
        and_armed(f);
        f.instruction(&W::If(BlockType::Empty));
        f.instruction(&W::Unreachable);
        f.instruction(&W::End);
    }
}

/// Emit one IR statement, charging every operator it costs to that statement's KIND.
///
/// # Why the accounting is a wrapper and not thirty call sites
/// The question "which guest lowering is expensive" is answered by a delta around the
/// whole arm, whatever the arm does, and a wrapper cannot drift out of step with the
/// match the way a per-arm counter would. [`Stmt::Guard`] nests, so a statement's charge
/// is its own delta MINUS what its children spent - otherwise every predicated
/// instruction would be attributed twice, once to itself and once to the guard.
fn emit_stmt(
    f: &mut Body,
    stmt: &Stmt,
    func_index: &BTreeMap<u32, u32>,
    base: u32,
    inline: &InlineImports,
    func_addr: u32,
) {
    let kind = StmtKind::of(stmt);
    let before = f.billed + f.unbilled;
    // This statement's own children accumulate here; the parent's running total is
    // parked for the duration so a nested guard cannot steal it.
    let parent_children = std::mem::take(&mut f.stmt_child_ops);
    emit_stmt_inner(f, stmt, func_index, base, inline, func_addr);
    // A direct call's return address is the `lr` the statement before it set.
    f.lr_set = match stmt {
        Stmt::SetReg(14, Value::Imm(lr)) => Some(*lr),
        _ => None,
    };
    let total = (f.billed + f.unbilled) - before;
    let own = total - std::mem::replace(&mut f.stmt_child_ops, parent_children + total);
    f.stmt_ops[kind as usize] += own;
    f.stmt_count[kind as usize] += 1;
}

fn emit_stmt_inner(
    f: &mut Body,
    stmt: &Stmt,
    func_index: &BTreeMap<u32, u32>,
    base: u32,
    inline: &InlineImports,
    func_addr: u32,
) {
    match stmt {
        Stmt::SetReg(r, v) => {
            emit_value(f, v, base);
            f.instruction(&W::GlobalSet(abi::reg_global(*r as usize)));
        }
        Stmt::Store { addr, data, size } => {
            if let Some(w) = watch_store_addr() {
                // Diagnostic: trap on a store to the watched guest address so the
                // writer surfaces with a backtrace (and the value in the reg dump).
                // Save offset and data in scratch locals, test the condition, trap,
                // then perform the real store from the locals.
                emit_addr(f, addr, base);
                f.instruction(&W::LocalSet(L_T0)); // L_T0 = guest addr - base
                emit_value(f, data, base);
                f.instruction(&W::LocalSet(L_T1)); // L_T1 = value
                if watch_store_arm_mode() {
                    // arm mode: on a store to the watched address, arm the latch when
                    // the value is non-zero, and trap on a zero store once armed.
                    f.instruction(&W::LocalGet(L_T0));
                    f.instruction(&W::I32Const(w.wrapping_sub(base) as i32));
                    f.instruction(&W::I32Eq);
                    and_armed(f);
                    f.instruction(&W::If(BlockType::Empty));
                    f.instruction(&W::LocalGet(L_T1));
                    f.instruction(&W::If(BlockType::Empty)); // value != 0 -> arm
                    f.instruction(&W::I32Const(1));
                    f.instruction(&W::GlobalSet(WATCH_ARMED_GLOBAL));
                    f.instruction(&W::Else); // value == 0 -> trap if armed
                    f.instruction(&W::GlobalGet(WATCH_ARMED_GLOBAL));
                    f.instruction(&W::If(BlockType::Empty));
                    f.instruction(&W::Unreachable);
                    f.instruction(&W::End);
                    f.instruction(&W::End);
                    f.instruction(&W::End);
                } else {
                    // >>> ANY STORE WHOSE BYTES OVERLAP THE WATCHED WORD, not only one starting
                    // >>> exactly on it. The exact test let a byte-wise or unaligned copy rewrite
                    // the word unseen - MEASURED on a football title, where the watch caught the
                    // allocator's store to a list slot and then stayed silent while the slot
                    // changed under it (a scene-end range watch saw the change). The store
                    // covers [off, off+n) and the word [w, w+4); they overlap exactly when
                    // `off - (w - n + 1)` is below `n + 3`, as an unsigned compare.
                    let n = match size {
                        MemSize::Byte => 1u32,
                        MemSize::Half => 2,
                        MemSize::Word => 4,
                    };
                    f.instruction(&W::LocalGet(L_T0));
                    f.instruction(&W::I32Const(w.wrapping_sub(base).wrapping_sub(n - 1) as i32));
                    f.instruction(&W::I32Sub);
                    f.instruction(&W::I32Const((n + 3) as i32));
                    f.instruction(&W::I32LtU);
                    if watch_store_nonzero() {
                        // AND value != 0.
                        f.instruction(&W::LocalGet(L_T1));
                        f.instruction(&W::I32Eqz);
                        f.instruction(&W::I32Eqz);
                        f.instruction(&W::I32And);
                    }
                    and_armed(f);
                    f.instruction(&W::If(BlockType::Empty));
                    if watch_store_log() {
                        // Log the writer (its own address, through the `svc` trace
                        // marker path) and carry on, so one run enumerates them all.
                        f.instruction(&W::I32Const(func_addr as i32));
                        f.instruction(&W::Call(SVC_FUNC));
                    } else {
                        // Matched: bump the shared counter and trap once past the skip window.
                        count_and_trap_past_skip(f);
                    }
                    f.instruction(&W::End);
                }
                f.instruction(&W::LocalGet(L_T0));
                emit_dirty_mark(f, L_DIRTY);
                f.instruction(&W::LocalGet(L_T1));
                f.instruction(&store_op(*size));
            } else {
                emit_addr(f, addr, base);
                emit_dirty_mark(f, L_DIRTY);
                emit_value(f, data, base);
                f.instruction(&store_op(*size));
            }
        }
        Stmt::FlagsAdd { a, b, cin, live } => emit_flags_add(f, a, b, cin, *live, base),
        // A logical flag update whose result nothing can observe is dropped whole - unlike
        // `FlagsAdd`, nothing reads back its intermediate. `value` is a pure expression by
        // construction (`ir::Value` has no side effects; a `Load` cannot fault, since the
        // guest's whole address space is the linear memory), so not evaluating it is not
        // observable either.
        Stmt::FlagsLogic { value, carry, live } => {
            if !live.has(abi::Flag::Z) {
                poison_flag(f, abi::Flag::Z);
            }
            if !live.has(abi::Flag::N) {
                poison_flag(f, abi::Flag::N);
            }
            match (live.has(abi::Flag::Z), live.has(abi::Flag::N)) {
                (false, false) => {}
                // Both: the original sequence exactly - `tee` feeds Z from the stack and
                // leaves the value in the scratch local for N.
                (true, true) => {
                    emit_value(f, value, base);
                    f.instruction(&W::LocalTee(L_T0));
                    f.instruction(&W::I32Eqz);
                    f.instruction(&W::GlobalSet(abi::flag_global(abi::Flag::Z)));
                    f.instruction(&W::LocalGet(L_T0));
                    f.instruction(&W::I32Const(31));
                    f.instruction(&W::I32ShrU);
                    f.instruction(&W::GlobalSet(abi::flag_global(abi::Flag::N)));
                }
                // Only one of them: the value is used once, so it never reaches the
                // scratch local at all.
                (true, false) => {
                    emit_value(f, value, base);
                    f.instruction(&W::I32Eqz);
                    f.instruction(&W::GlobalSet(abi::flag_global(abi::Flag::Z)));
                }
                (false, true) => {
                    emit_value(f, value, base);
                    f.instruction(&W::I32Const(31));
                    f.instruction(&W::I32ShrU);
                    f.instruction(&W::GlobalSet(abi::flag_global(abi::Flag::N)));
                }
            }
            if let Some(c) = carry {
                if live.has(abi::Flag::C) {
                    emit_value(f, c, base);
                    f.instruction(&W::I32Const(1));
                    f.instruction(&W::I32And);
                    f.instruction(&W::GlobalSet(abi::flag_global(abi::Flag::C)));
                } else {
                    poison_flag(f, abi::Flag::C);
                }
            }
        }
        Stmt::ExclSet(value) => {
            f.instruction(&W::I32Const(0));
            emit_value(f, value, base);
            f.instruction(&W::I32Store(MemArg { offset: EXCL_OFF.with(|c| c.get()), align: 2, memory_index: 0 }));
        }
        Stmt::LoadExcl { rt, rt2, addr, size } => emit_load_excl(f, *rt, *rt2, addr, *size, base),
        Stmt::StoreExcl { rd, rt, rt2, addr, size } => {
            emit_store_excl(f, *rd, *rt, *rt2, addr, *size, base, func_addr)
        }
        Stmt::ClearExcl => {
            f.instruction(&W::I32Const(0));
            f.instruction(&W::GlobalSet(EXCL_ADDR_GLOBAL));
        }
        Stmt::Fence => {
            f.instruction(&W::AtomicFence);
        }
        Stmt::Svc(imm) => {
            f.instruction(&W::I32Const(*imm as i32));
            f.instruction(&W::Call(SVC_FUNC));
        }
        Stmt::Import(index) => emit_import(f, *index, base, inline),
        Stmt::Rbit { rd, rm } => {
            // Reverse all 32 bits with the classic swap network, over a scratch
            // local (the input is read twice per step). Four masked adjacent-group
            // swaps, then a halfword swap (a rotate by 16).
            emit_value(f, rm, base);
            f.instruction(&W::LocalSet(L_T0));
            for (shift, mask) in [(1u32, 0x5555_5555u32), (2, 0x3333_3333), (4, 0x0f0f_0f0f), (8, 0x00ff_00ff)] {
                // ((x >> shift) & mask) | ((x & mask) << shift)
                f.instruction(&W::LocalGet(L_T0));
                f.instruction(&W::I32Const(shift as i32));
                f.instruction(&W::I32ShrU);
                f.instruction(&W::I32Const(mask as i32));
                f.instruction(&W::I32And);
                f.instruction(&W::LocalGet(L_T0));
                f.instruction(&W::I32Const(mask as i32));
                f.instruction(&W::I32And);
                f.instruction(&W::I32Const(shift as i32));
                f.instruction(&W::I32Shl);
                f.instruction(&W::I32Or);
                f.instruction(&W::LocalSet(L_T0));
            }
            // Swap the two 16-bit halves: (x << 16) | (x >> 16) == rotr 16.
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Const(16));
            f.instruction(&W::I32Rotr);
            f.instruction(&W::GlobalSet(abi::reg_global(*rd as usize)));
        }
        Stmt::MulLong { rdlo, rdhi, rn, rm, signed, accumulate } => {
            // Extend both operands to i64 (sign- or zero-extend), multiply, and
            // split the 64-bit product into its low and high 32-bit halves. The
            // full product is computed before either register is written, so an
            // operand that aliases a destination reads its old value first.
            let extend = |f: &mut Body| {
                if *signed {
                    f.instruction(&W::I64ExtendI32S);
                } else {
                    f.instruction(&W::I64ExtendI32U);
                }
            };
            emit_value(f, rn, base);
            extend(f);
            emit_value(f, rm, base);
            extend(f);
            f.instruction(&W::I64Mul);
            if *accumulate == crate::ir::MulLongAcc::Words {
                // + rdlo + rdhi (`umaal`), read before either is written.
                for r in [rdlo, rdhi] {
                    f.instruction(&W::GlobalGet(abi::reg_global(*r as usize)));
                    f.instruction(&W::I64ExtendI32U);
                    f.instruction(&W::I64Add);
                }
            }
            if *accumulate == crate::ir::MulLongAcc::Pair {
                // + the 64-bit value already in rdhi:rdlo (`smlal`/`umlal`), read before
                // either half is written.
                f.instruction(&W::GlobalGet(abi::reg_global(*rdhi as usize)));
                f.instruction(&W::I64ExtendI32U);
                f.instruction(&W::I64Const(32));
                f.instruction(&W::I64Shl);
                f.instruction(&W::GlobalGet(abi::reg_global(*rdlo as usize)));
                f.instruction(&W::I64ExtendI32U);
                f.instruction(&W::I64Or);
                f.instruction(&W::I64Add);
            }
            f.instruction(&W::LocalTee(L_D64)); // full product, kept for the high half
            f.instruction(&W::I32WrapI64); // low 32 bits
            f.instruction(&W::GlobalSet(abi::reg_global(*rdlo as usize)));
            f.instruction(&W::LocalGet(L_D64));
            f.instruction(&W::I64Const(32));
            f.instruction(&W::I64ShrU);
            f.instruction(&W::I32WrapI64); // high 32 bits
            f.instruction(&W::GlobalSet(abi::reg_global(*rdhi as usize)));
        }
        Stmt::MulHigh { rd, rn, rm, ra, sub, round } => {
            // All in i64, wrapping: ARM computes the 64-bit sum modulo 2^64 and keeps bits
            // 63:32, which is what an arithmetic shift of the wrapped sum yields.
            if let Some(a) = ra {
                emit_value(f, a, base);
                f.instruction(&W::I64ExtendI32U);
                f.instruction(&W::I64Const(32));
                f.instruction(&W::I64Shl);
            }
            emit_value(f, rn, base);
            f.instruction(&W::I64ExtendI32S);
            emit_value(f, rm, base);
            f.instruction(&W::I64ExtendI32S);
            f.instruction(&W::I64Mul);
            if ra.is_some() {
                f.instruction(&if *sub { W::I64Sub } else { W::I64Add });
            }
            if *round {
                f.instruction(&W::I64Const(0x8000_0000));
                f.instruction(&W::I64Add);
            }
            f.instruction(&W::I64Const(32));
            f.instruction(&W::I64ShrS);
            f.instruction(&W::I32WrapI64);
            f.instruction(&W::GlobalSet(abi::reg_global(*rd as usize)));
        }
        Stmt::Call { target } => {
            // A direct call to a discovered function. In the strict build every callee
            // is discovered, so the lookup always succeeds. In the lenient build a
            // block reached only speculatively (runaway decode of data) can hold a
            // `bl` to a bogus address that is not a real function; trap there rather
            // than fail the whole emit - the block is off the real execution path, and
            // if somehow reached it faults loudly.
            let tail = std::mem::take(&mut f.tail_next);
            let ret = f.lr_set;
            guard_snapshot(f);
            match func_index.get(target) {
                Some(&idx) if tail => {
                    f.instruction(&W::ReturnCall(idx));
                }
                Some(&idx) => {
                    f.instruction(&W::Call(idx));
                    emit_prof_mark(f, func_addr);
                }
                // A side module calling into the main module: through its slot in the table
                // they share (see `emit_side_module`).
                None => match side_main_slot(*target) {
                    Some(slot) => {
                        f.instruction(&W::I32Const(slot as i32));
                        if tail {
                            f.instruction(&W::ReturnCallIndirect { type_index: GUEST_TY, table_index: 0 });
                        } else {
                            f.instruction(&W::CallIndirect { type_index: GUEST_TY, table_index: 0 });
                            emit_prof_mark(f, func_addr);
                        }
                    }
                    None => {
                        f.instruction(&W::Unreachable);
                    }
                },
            }
            if !tail {
                guard_check(f);
                if let Some(ret) = ret {
                    emit_return_check(f, ret);
                }
            }
        }
        Stmt::CallIndirect { addr, set_lr } => {
            let tail = std::mem::take(&mut f.tail_next);
            guard_snapshot(f);
            // Push the runtime target address and this function's own address (as the
            // caller, for a `dispatch_miss` report), then call the module dispatcher,
            // which resolves the target to the matching translated function. Its
            // signature is `(target, caller)`, so both are on the stack.
            let dispatch = dispatch_func(func_index);
            let call = if tail { W::ReturnCall(dispatch) } else { W::Call(dispatch) };
            match set_lr {
                // `blx rN`: snapshot the target BEFORE writing lr, because the target
                // register can be lr itself (a compiler using lr as call-target
                // scratch) - writing lr first would dispatch to the return address.
                Some(lr) => {
                    emit_value(f, addr, base);
                    f.instruction(&W::LocalSet(L_T0));
                    f.instruction(&W::I32Const(*lr as i32));
                    f.instruction(&W::GlobalSet(abi::reg_global(14)));
                    f.instruction(&W::LocalGet(L_T0)); // target
                    f.instruction(&W::I32Const(func_addr as i32)); // caller
                    f.instruction(&call);
                    if !tail {
                        emit_prof_mark(f, func_addr);
                        emit_return_check(f, *lr);
                    }
                }
                // `bx rN` tail call: lr is untouched.
                None => {
                    emit_value(f, addr, base); // target
                    f.instruction(&W::I32Const(func_addr as i32)); // caller
                    f.instruction(&call);
                }
            }
            if !tail {
                guard_check(f);
            }
        }
        Stmt::Guard(cond, body) => {
            // A tail call under a condition stays one: it is the guard's own last statement.
            let tail = std::mem::take(&mut f.tail_next);
            emit_cond(f, *cond);
            f.instruction(&W::If(BlockType::Empty));
            // A guard body is its own run: every statement in it is predicated on the SAME
            // condition, so a mark inside it covers a later store inside it, and nothing
            // outside may lean on a mark that the condition might skip.
            let covered = plan_dirty_run(f, body);
            for (i, s) in body.iter().enumerate() {
                f.dirty_covered = covered[i];
                f.tail_next = tail && i + 1 == body.len();
                emit_stmt(f, s, func_index, base, inline, func_addr);
                f.tail_next = false;
                f.dirty_covered = false;
            }
            f.instruction(&W::End);
        }
        Stmt::Vfp(op) => emit_vfp(f, op),
        Stmt::VfpMem { reg, addr, load } => emit_vfp_mem(f, *reg, addr, *load, base, func_addr),
        Stmt::Neon(op) => emit_neon(f, op, base, func_addr),
        Stmt::SetThreadPtr(v) => {
            emit_value(f, v, base);
            f.instruction(&W::GlobalSet(abi::TP_GLOBAL));
        }
        Stmt::Parallel { op, rd, rn, rm } => emit_parallel(f, *op, *rd, *rn, *rm),
        Stmt::Sel { rd, rn, rm } => emit_sel(f, *rd, *rn, *rm),
        Stmt::ShiftRegFlags { kind, rd, rn, amount, set_flags, live } => {
            emit_shift_reg_flags(f, *kind, *rd, rn, amount, *set_flags, *live, base)
        }
        Stmt::Shifter { kind, rm, amount } => emit_shifter(f, *kind, rm, amount, base),
        Stmt::SetRet(v) => {
            if nonlocal_returns() {
                emit_value(f, v, base);
                f.instruction(&W::GlobalSet(ret_global()));
            }
        }
    }
}

/// >>> A RETURN THAT DOES NOT GO TO ITS CALLER IS A NON-LOCAL TRANSFER, AND IS FOLLOWED THERE.
///
/// A guest function is a wasm function and its return is a wasm `return`: control goes back
/// to the wasm caller. That is the device's behaviour only while the guest returns where its
/// caller called from. `longjmp`, a C++ exception's unwinder and an interpreter's own error
/// unwinder do not: they reset `sp` and jump into a frame further up - an interpreter catching
/// an error it raised (`lua_pcall`) does it on every error. Lowered as a return, that resumed
/// the frames the guest had just discarded, which ran code the device never runs (the
/// instructions after a call to a function that does not return) and soon faulted on a stack
/// pointer of zero.
///
/// So every return records the address it really goes to (`lr`, or the pc a `pop {.., pc}`
/// loads - [`Stmt::SetRet`]) in the RET global, and every call site checks it when the callee
/// returns. A frame whose own return address it is carries on; any other frame is one the
/// guest discarded, and returns at once, so the transfer travels up the wasm stack until it
/// reaches the frame it was meant for. A few operators per call; `VITASLOP_NONLOCAL_RETURNS=0`
/// is the arm without them.
pub fn nonlocal_returns() -> bool {
    use std::sync::OnceLock;
    static FROM_ENV: OnceLock<bool> = OnceLock::new();
    NONLOCAL_RETURNS.with(|c| c.get()).unwrap_or_else(|| {
        *FROM_ENV.get_or_init(|| std::env::var("VITASLOP_NONLOCAL_RETURNS").map(|v| v.trim() != "0").unwrap_or(true))
    })
}

/// Choose whether emitted modules follow non-local returns, overriding the knob above.
pub fn set_nonlocal_returns(on: bool) {
    NONLOCAL_RETURNS.with(|c| c.set(Some(on)));
}

thread_local! {
    /// Per-thread override of [`nonlocal_returns`].
    static NONLOCAL_RETURNS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The RET global: where the last guest return went (see [`nonlocal_returns`]). The last
/// global, after the SMP ones in an SMP build, so no other index moves.
fn ret_global() -> u32 {
    if smp() { EXCL_VER_GLOBAL + 1 } else { abi::WORK_GLOBAL + 1 }
}

/// Whether the block of `func` at `addr` records its own return address - see [`block_sets_ret`].
pub(super) fn sets_ret(func: &Func, addr: u32) -> bool {
    func.block_index(addr).is_some_and(|i| block_sets_ret(&func.blocks[i]))
}

/// Whether `block` records its own return address ([`Stmt::SetRet`]), at any depth of guard.
fn block_sets_ret(block: &Block) -> bool {
    fn any(stmts: &[Stmt]) -> bool {
        stmts.iter().any(|s| match s {
            Stmt::SetRet(_) => true,
            Stmt::Guard(_, body) => any(body),
            _ => false,
        })
    }
    any(&block.stmts)
}

/// A guest return: record where it goes - `lr`, unless the block said otherwise - then leave.
fn emit_return(f: &mut Body, block_sets_ret: bool) {
    if nonlocal_returns() && !block_sets_ret {
        // Through `instruction`, so a promoted `lr` is read from its local.
        f.instruction(&W::GlobalGet(abi::reg_global(abi::LR)));
        f.instruction(&W::GlobalSet(ret_global()));
    }
    f.instruction(&W::Return);
}

/// After a call that set `lr` to `ret`: unless the callee returned there, this frame is one a
/// non-local transfer discarded, and it returns too (see [`nonlocal_returns`]).
fn emit_return_check(f: &mut Body, ret: u32) {
    if !nonlocal_returns() {
        return;
    }
    f.untolled(&W::GlobalGet(ret_global()));
    f.untolled(&W::I32Const(!1));
    f.untolled(&W::I32And);
    f.untolled(&W::I32Const((ret & !1) as i32));
    f.untolled(&W::I32Ne);
    f.instruction(&W::If(BlockType::Empty));
    f.instruction(&W::Return);
    f.instruction(&W::End);
}

/// [`Stmt::Shifter`]: the operand into [`L_SHV`], its carry-out into [`L_SHC`], both exact
/// for every amount `rs[7:0]` can hold. Scratch: L_T0 = rm, L_T1 = amount.
///
/// wasm `select` is `a b c -> (c != 0 ? a : b)`; every shift below is guarded by one, because
/// a wasm shift takes its count mod 32 and ARM's does not.
fn emit_shifter(f: &mut Body, kind: crate::ir::ShifterKind, rm: &Value, amount: &Value, base: u32) {
    use crate::ir::ShifterKind::*;
    emit_value(f, rm, base);
    f.instruction(&W::LocalSet(L_T0));
    if kind == Rrx {
        // (rm >> 1) | (C << 31), carry-out rm[0].
        f.instruction(&W::LocalGet(L_T0));
        f.instruction(&W::I32Const(1));
        f.instruction(&W::I32ShrU);
        f.instruction(&W::GlobalGet(abi::flag_global(abi::Flag::C)));
        f.instruction(&W::I32Const(31));
        f.instruction(&W::I32Shl);
        f.instruction(&W::I32Or);
        f.instruction(&W::LocalSet(L_SHV));
        f.instruction(&W::LocalGet(L_T0));
        f.instruction(&W::I32Const(1));
        f.instruction(&W::I32And);
        f.instruction(&W::LocalSet(L_SHC));
        return;
    }
    emit_value(f, amount, base);
    f.instruction(&W::I32Const(0xff));
    f.instruction(&W::I32And);
    f.instruction(&W::LocalSet(L_T1));
    let bit = |f: &mut Body, shift_from: &dyn Fn(&mut Body)| {
        // (rm >> shift) & 1, shift on the stack from `shift_from`.
        f.instruction(&W::LocalGet(L_T0));
        shift_from(f);
        f.instruction(&W::I32ShrU);
        f.instruction(&W::I32Const(1));
        f.instruction(&W::I32And);
    };
    let amount_minus_one = |f: &mut Body| {
        f.instruction(&W::LocalGet(L_T1));
        f.instruction(&W::I32Const(1));
        f.instruction(&W::I32Sub);
    };
    let below = |f: &mut Body, n: i32| {
        f.instruction(&W::LocalGet(L_T1));
        f.instruction(&W::I32Const(n));
        f.instruction(&W::I32LtU);
    };
    // The operand.
    match kind {
        Lsl | Lsr => {
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(if kind == Lsl { &W::I32Shl } else { &W::I32ShrU });
            f.instruction(&W::I32Const(0));
            below(f, 32);
            f.instruction(&W::Select);
        }
        Asr => {
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32ShrS);
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Const(31));
            f.instruction(&W::I32ShrS);
            below(f, 32);
            f.instruction(&W::Select);
        }
        // A rotate by any amount is a rotate by it mod 32.
        Ror | Rrx => {
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Rotr);
        }
    }
    f.instruction(&W::LocalSet(L_SHV));
    // The carry-out for a non-zero amount...
    match kind {
        // amount <= 32 ? rm[32 - amount] : 0
        Lsl => {
            bit(f, &|f: &mut Body| {
                f.instruction(&W::I32Const(32));
                f.instruction(&W::LocalGet(L_T1));
                f.instruction(&W::I32Sub);
            });
            f.instruction(&W::I32Const(0));
            below(f, 33);
            f.instruction(&W::Select);
        }
        // amount <= 32 ? rm[amount - 1] : 0
        Lsr => {
            bit(f, &amount_minus_one);
            f.instruction(&W::I32Const(0));
            below(f, 33);
            f.instruction(&W::Select);
        }
        // amount <= 32 ? rm[amount - 1] : rm[31]
        Asr => {
            bit(f, &amount_minus_one);
            bit(f, &|f: &mut Body| {
                f.instruction(&W::I32Const(31));
            });
            below(f, 33);
            f.instruction(&W::Select);
        }
        // rm[(amount - 1) mod 32]: the top bit of the result.
        Ror | Rrx => bit(f, &|f: &mut Body| {
            amount_minus_one(f);
            f.instruction(&W::I32Const(31));
            f.instruction(&W::I32And);
        }),
    }
    // ...and the old carry for a zero one.
    f.instruction(&W::GlobalGet(abi::flag_global(abi::Flag::C)));
    f.instruction(&W::LocalGet(L_T1));
    f.instruction(&W::Select);
    f.instruction(&W::LocalSet(L_SHC));
}

/// Push byte `i` (0..3) of register `r`, zero-extended: `(r >> 8i) & 0xff`.
fn push_reg_byte(f: &mut Body, r: u8, i: u32) {
    f.instruction(&W::GlobalGet(abi::reg_global(r as usize)));
    if i != 0 {
        f.instruction(&W::I32Const((8 * i) as i32));
        f.instruction(&W::I32ShrU);
    }
    f.instruction(&W::I32Const(0xff));
    f.instruction(&W::I32And);
}

/// Push the lane of register `r` that starts at bit `shift` and is `bits` wide, sign- or
/// zero-extended to i32.
fn push_reg_lane(f: &mut Body, r: u8, shift: u32, bits: u32, signed: bool) {
    f.instruction(&W::GlobalGet(abi::reg_global(r as usize)));
    if signed {
        let up = 32 - shift - bits;
        if up != 0 {
            f.instruction(&W::I32Const(up as i32));
            f.instruction(&W::I32Shl);
        }
        f.instruction(&W::I32Const((32 - bits) as i32));
        f.instruction(&W::I32ShrS);
    } else {
        if shift != 0 {
            f.instruction(&W::I32Const(shift as i32));
            f.instruction(&W::I32ShrU);
        }
        f.instruction(&W::I32Const(((1u64 << bits) - 1) as i32));
        f.instruction(&W::I32And);
    }
}

/// A parallel add/subtract ([`Stmt::Parallel`]). Each lane's exact sum or difference
/// (both lanes extended to i32, so it cannot overflow) lands in `L_T0`, is wrapped,
/// clamped or halved there, and is or-ed into the result in `L_T2`. A modulo form also
/// builds the GE mask in `L_T1` - per lane `sum >= 0` signed, the carry-out for an
/// unsigned add, no borrow for an unsigned subtract, one GE bit per byte and two per
/// halfword - and moves it to `L_GE` only at the end. Both are staged before `rd` is
/// written, so `rd` aliasing `rn`/`rm` (e.g. `uadd8 r2, r2, ip`) is safe.
fn emit_parallel(f: &mut Body, op: ParallelOp, rd: u8, rn: u8, rm: u8) {
    use ParallelLanes as L;
    // Per lane: (lane shift, rn's lane shift, rm's lane shift, add?).
    let lanes: &[(u32, u32, bool)] = match op.lanes {
        L::Add8 => &[(0, 0, true), (8, 8, true), (16, 16, true), (24, 24, true)],
        L::Sub8 => &[(0, 0, false), (8, 8, false), (16, 16, false), (24, 24, false)],
        L::Add16 => &[(0, 0, true), (16, 16, true)],
        L::Sub16 => &[(0, 0, false), (16, 16, false)],
        L::Asx => &[(0, 16, false), (16, 0, true)],
        L::Sax => &[(0, 16, true), (16, 0, false)],
    };
    let bits = if matches!(op.lanes, L::Add8 | L::Sub8) { 8 } else { 16 };
    let sets_ge = op.kind == ParallelKind::Modulo;
    f.instruction(&W::I32Const(0));
    f.instruction(&W::LocalSet(L_T2));
    if sets_ge {
        f.instruction(&W::I32Const(0));
        f.instruction(&W::LocalSet(L_T1));
    }
    for &(shift, m_shift, add) in lanes {
        push_reg_lane(f, rn, shift, bits, op.signed);
        push_reg_lane(f, rm, m_shift, bits, op.signed);
        f.instruction(if add { &W::I32Add } else { &W::I32Sub });
        f.instruction(&W::LocalSet(L_T0));
        match op.kind {
            ParallelKind::Modulo => {
                // GE: signed lanes test sum >= 0; an unsigned add tests the carry-out
                // (sum >= 2^bits); an unsigned subtract tests for no borrow (diff >= 0).
                f.instruction(&W::LocalGet(L_T0));
                let limit = if !op.signed && add { 1i32 << bits } else { 0 };
                f.instruction(&W::I32Const(limit));
                f.instruction(&W::I32GeS);
                let ge_bits = if bits == 8 { 1 } else { 3 };
                let ge_at = shift / 8;
                f.instruction(&W::I32Const(ge_bits << ge_at));
                f.instruction(&W::I32Mul);
                f.instruction(&W::LocalGet(L_T1));
                f.instruction(&W::I32Or);
                f.instruction(&W::LocalSet(L_T1));
            }
            ParallelKind::Saturate => {
                let (lo, hi) = if op.signed {
                    (-(1i32 << (bits - 1)), (1i32 << (bits - 1)) - 1)
                } else {
                    (0, (1i32 << bits) - 1)
                };
                // L_T0 = min(L_T0, hi), then max(L_T0, lo) - signed compares, the exact
                // result is a small signed i32 either way.
                for (bound, cmp) in [(hi, W::I32GtS), (lo, W::I32LtS)] {
                    f.instruction(&W::I32Const(bound));
                    f.instruction(&W::LocalGet(L_T0));
                    f.instruction(&W::LocalGet(L_T0));
                    f.instruction(&W::I32Const(bound));
                    f.instruction(&cmp);
                    f.instruction(&W::Select);
                    f.instruction(&W::LocalSet(L_T0));
                }
            }
            ParallelKind::Halve => {
                // The exact (bits+1)-bit result shifted right by one; an arithmetic
                // shift is right for both signs - the lane keeps only its low bits.
                f.instruction(&W::LocalGet(L_T0));
                f.instruction(&W::I32Const(1));
                f.instruction(&W::I32ShrS);
                f.instruction(&W::LocalSet(L_T0));
            }
        }
        f.instruction(&W::LocalGet(L_T2));
        f.instruction(&W::LocalGet(L_T0));
        f.instruction(&W::I32Const(((1u64 << bits) - 1) as i32));
        f.instruction(&W::I32And);
        if shift != 0 {
            f.instruction(&W::I32Const(shift as i32));
            f.instruction(&W::I32Shl);
        }
        f.instruction(&W::I32Or);
        f.instruction(&W::LocalSet(L_T2));
    }
    if sets_ge {
        f.instruction(&W::LocalGet(L_T1));
        f.instruction(&W::LocalSet(L_GE));
    }
    f.instruction(&W::LocalGet(L_T2));
    f.instruction(&W::GlobalSet(abi::reg_global(rd as usize)));
}

/// `sel rd, rn, rm`: for each byte, pick `rn`'s byte where the GE bit (in `L_GE`)
/// is set, else `rm`'s. Branchless per byte via a 0x00/0xff mask; staged in
/// `L_T2` before writing `rd` so aliasing is safe.
fn emit_sel(f: &mut Body, rd: u8, rn: u8, rm: u8) {
    f.instruction(&W::I32Const(0));
    f.instruction(&W::LocalSet(L_T2)); // result accumulator
    for i in 0..4u32 {
        // L_T1 = mask = 0 - ((GE >> i) & 1)   (0x00000000 or 0xffffffff)
        f.instruction(&W::I32Const(0));
        f.instruction(&W::LocalGet(L_GE));
        if i != 0 {
            f.instruction(&W::I32Const(i as i32));
            f.instruction(&W::I32ShrU);
        }
        f.instruction(&W::I32Const(1));
        f.instruction(&W::I32And);
        f.instruction(&W::I32Sub);
        f.instruction(&W::LocalSet(L_T1));
        // L_T0 = rn.byte[i], L_T3 = rm.byte[i]
        push_reg_byte(f, rn, i);
        f.instruction(&W::LocalSet(L_T0));
        push_reg_byte(f, rm, i);
        f.instruction(&W::LocalSet(L_T3));
        // chosen = rm ^ ((rn ^ rm) & mask)  == mask ? rn : rm
        f.instruction(&W::LocalGet(L_T3));
        f.instruction(&W::LocalGet(L_T0));
        f.instruction(&W::LocalGet(L_T3));
        f.instruction(&W::I32Xor);
        f.instruction(&W::LocalGet(L_T1));
        f.instruction(&W::I32And);
        f.instruction(&W::I32Xor);
        // result |= chosen << 8i
        if i != 0 {
            f.instruction(&W::I32Const((8 * i) as i32));
            f.instruction(&W::I32Shl);
        }
        f.instruction(&W::LocalGet(L_T2));
        f.instruction(&W::I32Or);
        f.instruction(&W::LocalSet(L_T2));
    }
    f.instruction(&W::LocalGet(L_T2));
    f.instruction(&W::GlobalSet(abi::reg_global(rd as usize)));
}

/// Emit the exact ARM register-controlled shift `lsl/lsr/asr Rd, Rn, Rm` where the
/// amount is a runtime value (`Rm[7:0]`, 0..255). wasm shifts mask the amount mod 32,
/// so `lsl` by >=32 must be forced to 0 (not `Rn << (amt & 31)`); and ARM's shifter
/// carry-out for a ZERO amount is the OLD carry (unchanged), which no constant carry
/// expression captures - so both the result and the carry are modeled explicitly. Sets
/// N,Z,C when `set_flags` (a shift never affects V). Scratch: L_T0=value, L_T1=amount,
/// L_T2=result, L_T3=carry. `value`/`amount` are read before `rd` is written, so a
/// shift whose amount or source aliases `rd` (e.g. `lsls r0, r3, r0`) is correct.
fn emit_shift_reg_flags(
    f: &mut Body,
    kind: crate::ir::ShiftKind,
    rd: u8,
    rn: &Value,
    amount: &Value,
    set_flags: bool,
    live: FlagMask,
    base: u32,
) {
    use crate::ir::ShiftKind::*;
    emit_value(f, rn, base);
    f.instruction(&W::LocalSet(L_T0)); // value
    emit_value(f, amount, base);
    f.instruction(&W::I32Const(0xff));
    f.instruction(&W::I32And);
    f.instruction(&W::LocalSet(L_T1)); // amt = Rm[7:0]

    // result -> L_T2. wasm Select is `a b c -> (c != 0 ? a : b)`.
    match kind {
        Lsl => {
            // amt < 32 ? val << amt : 0
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Shl);
            f.instruction(&W::I32Const(0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Const(32));
            f.instruction(&W::I32LtU);
            f.instruction(&W::Select);
        }
        Lsr => {
            // amt < 32 ? val >>u amt : 0
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32ShrU);
            f.instruction(&W::I32Const(0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Const(32));
            f.instruction(&W::I32LtU);
            f.instruction(&W::Select);
        }
        Asr => {
            // amt < 32 ? val >>s amt : val >>s 31  (arithmetic sign-fill for amt>=32)
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32ShrS);
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Const(31));
            f.instruction(&W::I32ShrS);
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Const(32));
            f.instruction(&W::I32LtU);
            f.instruction(&W::Select);
        }
    }
    f.instruction(&W::LocalSet(L_T2));
    f.instruction(&W::LocalGet(L_T2));
    f.instruction(&W::GlobalSet(abi::reg_global(rd as usize)));

    if !set_flags {
        return;
    }
    // Z = (result == 0); N = result[31].
    if live.has(abi::Flag::Z) {
        f.instruction(&W::LocalGet(L_T2));
        f.instruction(&W::I32Eqz);
        f.instruction(&W::GlobalSet(abi::flag_global(abi::Flag::Z)));
    } else {
        poison_flag(f, abi::Flag::Z);
    }
    if live.has(abi::Flag::N) {
        f.instruction(&W::LocalGet(L_T2));
        f.instruction(&W::I32Const(31));
        f.instruction(&W::I32ShrU);
        f.instruction(&W::GlobalSet(abi::flag_global(abi::Flag::N)));
    } else {
        poison_flag(f, abi::Flag::N);
    }
    // The exact shifter carry-out is the expensive half of this form - a per-kind
    // sequence plus a select against the old C for a zero amount. Skipping it when no
    // reader can see C is the whole point of the mask here.
    if !live.has(abi::Flag::C) {
        poison_flag(f, abi::Flag::C);
        return;
    }
    // Shifter carry-out for a NON-zero amount -> L_T3 (the amt==0 case is folded in
    // by the final select, which keeps the old C).
    match kind {
        Lsl => {
            // amt <= 32 ? (val >>u (32 - amt)) & 1 : 0   [amt in 1..=32 -> shift 0..=31]
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Const(32));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Sub);
            f.instruction(&W::I32ShrU);
            f.instruction(&W::I32Const(1));
            f.instruction(&W::I32And);
            f.instruction(&W::I32Const(0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Const(32));
            f.instruction(&W::I32LeU);
            f.instruction(&W::Select);
        }
        Lsr => {
            // amt <= 32 ? (val >>u (amt - 1)) & 1 : 0    [amt in 1..=32 -> shift 0..=31]
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Const(1));
            f.instruction(&W::I32Sub);
            f.instruction(&W::I32ShrU);
            f.instruction(&W::I32Const(1));
            f.instruction(&W::I32And);
            f.instruction(&W::I32Const(0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Const(32));
            f.instruction(&W::I32LeU);
            f.instruction(&W::Select);
        }
        Asr => {
            // (val >>s min(amt - 1, 31)) & 1   [amt>=32 -> the sign bit; ASR carry is
            // defined for all amounts, so no amt>32 zero branch].
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Const(1));
            f.instruction(&W::I32Sub);
            f.instruction(&W::I32Const(31));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Const(32));
            f.instruction(&W::I32LtU);
            f.instruction(&W::Select); // min(amt-1, 31)
            f.instruction(&W::I32ShrS);
            f.instruction(&W::I32Const(1));
            f.instruction(&W::I32And);
        }
    }
    f.instruction(&W::LocalSet(L_T3));
    // C = (amt == 0) ? old_C : L_T3
    f.instruction(&W::GlobalGet(abi::flag_global(abi::Flag::C)));
    f.instruction(&W::LocalGet(L_T3));
    f.instruction(&W::LocalGet(L_T1));
    f.instruction(&W::I32Eqz);
    f.instruction(&W::Select);
    f.instruction(&W::GlobalSet(abi::flag_global(abi::Flag::C)));
}

// --- VFP / floating-point emission ---------------------------------------

/// Push S`n` interpreted as an f32.
fn get_s_f32(f: &mut Body, n: u8) {
    f.instruction(&W::GlobalGet(abi::vfp_s_global(n)));
    f.instruction(&W::F32ReinterpretI32);
}

/// Store the f32 on the stack into S`n` (as raw bits).
fn set_s_f32(f: &mut Body, n: u8) {
    f.instruction(&W::I32ReinterpretF32);
    f.instruction(&W::GlobalSet(abi::vfp_s_global(n)));
}

// --- The low-bank NEON cache (see `NqState`) --------------------------------

/// The cache local holding low-bank quad `k` (0..8).
fn nq_local(k: u8) -> u32 {
    L_NQ0 + u32::from(k)
}

/// Whether the cache may TAKE low-bank quad `k` for the statement being emitted: the
/// statement is in a cached run and the run's plan says the quad pays.
fn nq_on(f: &Body, k: u8) -> bool {
    f.nq_enabled && (k as usize) < abi::VFP_Q_HI_FIRST && f.nq_allow[k as usize]
}

/// Whether low-bank quad `k` is HELD right now - the only condition under which a
/// double-register access goes through the local. See [`plan_neon_run`] for why a
/// double access never populates the cache on its own.
fn nq_held(f: &Body, k: u8) -> bool {
    f.nq_enabled && (k as usize) < abi::VFP_Q_HI_FIRST && f.nq[k as usize] != NqState::Absent
}

/// Every low-bank quad a statement touches, as `(quad-level accesses, double-level
/// accesses)` per quad, added into `q` and `d`. A `Q(k)` operand is a quad access; a
/// `D(n)` operand (`n < 16`) is a double access to quad `n / 2`. Raw `u8` double fields
/// (a scalar's source, a lane move's register, a table, an element transfer) count as
/// doubles too. Approximate by design - it steers a policy, not a result.
fn count_neon_regs(s: &crate::ir::NeonStmt, q: &mut [u32; 8], d: &mut [u32; 8]) {
    use crate::ir::NeonReg;
    use crate::ir::NeonStmt::*;
    let mut reg = |r: &NeonReg| match *r {
        NeonReg::Q(k) if (k as usize) < abi::VFP_Q_HI_FIRST => q[k as usize] += 1,
        NeonReg::D(n) if (n as usize) < abi::VFP_D_HI_FIRST => d[(n / 2) as usize] += 1,
        _ => {}
    };
    let dn = |n: u8, d: &mut [u32; 8]| {
        if (n as usize) < abi::VFP_D_HI_FIRST {
            d[(n / 2) as usize] += 1;
        }
    };
    match s {
        Bin { dst, a, b, .. }
        | RecipStep { dst, a, b, .. }
        | PairAdd { dst, a, b, .. }
        | WideAddSub { dst, a, b, .. }
        | WideAbd { dst, a, b, .. }
        | Ext { dst, a, b, .. }
        | Cmp { dst, a, b, .. }
        | CmpAbs { dst, a, b, .. }
        | PairMinMax { dst, a, b, .. }
        | Test { dst, a, b, .. }
        | MulHigh { dst, a, b, .. }
        | HighNarrow { dst, a, b, .. }
        | Bitwise { dst, a, b, .. } => {
            reg(dst);
            reg(a);
            reg(b);
        }
        MulAcc { dst, a, b, .. } | WideMul { dst, a, b, .. } | AbdAcc { dst, a, b, .. } => {
            reg(dst);
            reg(dst);
            reg(a);
            reg(b);
        }
        MulScalar { dst, a, src, .. } => {
            reg(dst);
            reg(a);
            dn(*src, d);
        }
        WideMulScalar { dst, a, src, .. } => {
            reg(dst);
            reg(dst);
            reg(a);
            dn(*src, d);
        }
        ReciprocalEstimate { dst, src, .. }
        | Widen { dst, a: src, .. }
        | PairLong { dst, a: src, .. }
        | Unary { dst, a: src, .. }
        | ShiftImm { dst, src, .. }
        | CvtFloatInt { dst, src, .. }
        | CvtHalfToFloat { dst, src }
        | CvtFloatToHalf { dst, src }
        | CmpZero { dst, src, .. }
        | Rev { dst, src, .. }
        | Not { dst, src }
        | PopCount { dst, src }
        | CountLeading { dst, src, .. }
        | SatAbsNeg { dst, src, .. }
        | NarrowShift { dst, src, .. }
        | WidenShift { dst, src, .. }
        | Narrow { dst, src, .. }
        | NarrowSat { dst, src, .. } => {
            reg(dst);
            reg(src);
        }
        ShiftReg { dst, src, amt, .. } => {
            reg(dst);
            reg(src);
            reg(amt);
        }
        Permute { a, b, .. } => {
            reg(a);
            reg(a);
            reg(b);
            reg(b);
        }
        BitwiseImm { dst, .. } => {
            reg(dst);
            reg(dst);
        }
        MovImm { dst, .. } | DupCore { dst, .. } | MovImm64 { dst, .. } => reg(dst),
        DupLane { dst, src, .. } => {
            reg(dst);
            dn(*src, d);
        }
        MovLane { dreg, .. } => dn(*dreg, d),
        TableLookup { dst, table, len, index, .. } => {
            dn(*dst, d);
            dn(*index, d);
            for i in 0..*len {
                dn(table.wrapping_add(i), d);
            }
        }
        ElemMem { d: n, .. } => dn(*n, d),
    }
}

/// Decide, for the cacheable run beginning at `stmts[0]`, which low-bank quads the cache
/// should hold.
///
/// # The cost model this encodes
/// Uncached, a quad read is 8 operators and a quad write 9; a double read is 7 and a
/// double write 7. Cached, the first quad read gathers (9), every later access is 1,
/// a quad write is 1, a double read of a held quad is 3, a double write 5, and each
/// dirty quad pays a 12-operator write-back once at the end of the run. So the cache
/// PAYS when a quad is touched at quad level and touched again, and LOSES on a quad
/// touched once - most of all on a lone double write, where gathering the whole quad
/// to replace one half and writing all four lanes back would cost four times the
/// scatter it replaces. MEASURED before this rule existed: the whole title's expansion
/// fell 2.5% but the second-hottest NEON function, which is loops of short blocks over
/// doubles, did not get cheaper.
///
/// Hence: a quad is held only if the run has at least one QUAD-level access to it and
/// at least two accesses in all; and a double access never populates the cache by
/// itself ([`nq_held`]) - it rides a quad that quad-level code already brought in.
fn plan_neon_run(stmts: &[Stmt]) -> [bool; NQ_COUNT as usize] {
    let mut q = [0u32; 8];
    let mut d = [0u32; 8];
    for s in stmts {
        match s {
            Stmt::Neon(op) => count_neon_regs(op, &mut q, &mut d),
            Stmt::VfpMem { reg: crate::ir::VfpReg::D(n), .. } => {
                if (*n as usize) < abi::VFP_D_HI_FIRST {
                    d[(n / 2) as usize] += 1;
                }
            }
            s if neon_run_member(s) => {}
            _ => break,
        }
    }
    std::array::from_fn(|k| q[k] >= 1 && q[k] + d[k] >= 2)
}

/// Whether a statement may sit inside a cached run - it reaches low-bank state only
/// through the cache-aware accessors, or not at all. See [`NqState`].
fn neon_run_member(stmt: &Stmt) -> bool {
    matches!(
        stmt,
        Stmt::Neon(..)
            | Stmt::VfpMem { reg: crate::ir::VfpReg::D(_), .. }
            | Stmt::SetReg(..)
            | Stmt::Store { .. }
            | Stmt::FlagsAdd { .. }
            | Stmt::FlagsLogic { .. }
            | Stmt::Rbit { .. }
            | Stmt::MulLong { .. }
            | Stmt::MulHigh { .. }
            | Stmt::Parallel { .. }
            | Stmt::Sel { .. }
            | Stmt::ShiftRegFlags { .. }
    )
}

/// Make sure low-bank quad `k` is in its local: gather it from its four `s` globals if the
/// local holds nothing. Leaves the operand stack as it found it.
fn nq_load(f: &mut Body, k: u8) {
    if f.nq[k as usize] != NqState::Absent {
        f.nq_hits += 1;
        return;
    }
    let s = 4 * k;
    f.instruction(&W::GlobalGet(abi::vfp_s_global(s)));
    f.instruction(&W::I32x4Splat);
    f.instruction(&W::GlobalGet(abi::vfp_s_global(s + 1)));
    f.instruction(&W::I32x4ReplaceLane(1));
    f.instruction(&W::GlobalGet(abi::vfp_s_global(s + 2)));
    f.instruction(&W::I32x4ReplaceLane(2));
    f.instruction(&W::GlobalGet(abi::vfp_s_global(s + 3)));
    f.instruction(&W::I32x4ReplaceLane(3));
    f.instruction(&W::LocalSet(nq_local(k)));
    f.nq[k as usize] = NqState::Clean;
    f.nq_dirty[k as usize] = 0;
    f.nq_gathers += 1;
}

/// Write every dirty quad back to its globals and empty the cache. The point at which the
/// globals become the architectural state again - emitted before anything that could read
/// them another way (see [`NqState`]). A no-op when nothing is cached, which is every
/// block that has no low-bank NEON in it.
fn nq_flush(f: &mut Body) {
    for k in 0..NQ_COUNT as u8 {
        if f.nq[k as usize] == NqState::Dirty {
            let s = 4 * k;
            for lane in 0..4u8 {
                if f.nq_dirty[k as usize] & (1 << (lane / 2)) == 0 {
                    continue;
                }
                f.instruction(&W::LocalGet(nq_local(k)));
                f.instruction(&W::I32x4ExtractLane(lane));
                f.instruction(&W::GlobalSet(abi::vfp_s_global(s + lane)));
            }
            f.nq_writebacks += 1;
        }
        f.nq[k as usize] = NqState::Absent;
        f.nq_dirty[k as usize] = 0;
    }
}

/// Push the raw 64 bits of D`n` as an i64. Low bank (n < 16): merge the two S
/// halves - or, inside a cached run, extract the `i64x2` lane of the cached quad.
/// Upper bank (n >= 16): extract `i64x2` lane `n & 1` of the quad `q(n/2)`.
fn get_d_bits(f: &mut Body, n: u8) {
    if (n as usize) < abi::VFP_D_HI_FIRST {
        if nq_held(f, n / 2) {
            f.instruction(&W::LocalGet(nq_local(n / 2)));
            f.instruction(&W::I64x2ExtractLane(n & 1));
            return;
        }
        let lo = 2 * n;
        let hi = 2 * n + 1;
        f.instruction(&W::GlobalGet(abi::vfp_s_global(hi)));
        f.instruction(&W::I64ExtendI32U);
        f.instruction(&W::I64Const(32));
        f.instruction(&W::I64Shl);
        f.instruction(&W::GlobalGet(abi::vfp_s_global(lo)));
        f.instruction(&W::I64ExtendI32U);
        f.instruction(&W::I64Or);
    } else {
        f.instruction(&W::GlobalGet(abi::vfp_qhi_global(n / 2)));
        f.instruction(&W::I64x2ExtractLane(n & 1));
    }
}

/// Store the raw i64 on the stack into D`n`. Low bank (n < 16): split into the two
/// S halves. Upper bank (n >= 16): replace `i64x2` lane `n & 1` of quad `q(n/2)`,
/// leaving the sibling D untouched. Uses the i64 scratch local.
fn set_d_bits(f: &mut Body, n: u8) {
    if (n as usize) < abi::VFP_D_HI_FIRST {
        if nq_held(f, n / 2) {
            // The quad is held, so the lane goes into the local (the sibling lane is
            // already there) and the write-back is owed. Same read-modify-write shape as
            // the upper bank, against a local. A quad that is NOT held takes the scatter
            // below and leaves the cache alone - see `plan_neon_run`.
            let q = n / 2;
            f.instruction(&W::LocalSet(L_D64));
            f.instruction(&W::LocalGet(nq_local(q)));
            f.instruction(&W::LocalGet(L_D64));
            f.instruction(&W::I64x2ReplaceLane(n & 1));
            f.instruction(&W::LocalSet(nq_local(q)));
            f.nq[q as usize] = NqState::Dirty;
            f.nq_dirty[q as usize] |= 1 << (n & 1);
            return;
        }
        let lo = 2 * n;
        let hi = 2 * n + 1;
        f.instruction(&W::LocalSet(L_D64));
        f.instruction(&W::LocalGet(L_D64));
        f.instruction(&W::I32WrapI64);
        f.instruction(&W::GlobalSet(abi::vfp_s_global(lo)));
        f.instruction(&W::LocalGet(L_D64));
        f.instruction(&W::I64Const(32));
        f.instruction(&W::I64ShrU);
        f.instruction(&W::I32WrapI64);
        f.instruction(&W::GlobalSet(abi::vfp_s_global(hi)));
    } else {
        // Read-modify-write the quad so the sibling D lane survives.
        let q = abi::vfp_qhi_global(n / 2);
        f.instruction(&W::LocalSet(L_D64));
        f.instruction(&W::GlobalGet(q));
        f.instruction(&W::LocalGet(L_D64));
        f.instruction(&W::I64x2ReplaceLane(n & 1));
        f.instruction(&W::GlobalSet(q));
    }
}

/// Push D`n` interpreted as an f64 (its raw 64 bits reinterpreted).
fn get_d_f64(f: &mut Body, n: u8) {
    get_d_bits(f, n);
    f.instruction(&W::F64ReinterpretI64);
}

/// Store the f64 on the stack into D`n` (as raw bits).
fn set_d_f64(f: &mut Body, n: u8) {
    f.instruction(&W::I64ReinterpretF64);
    set_d_bits(f, n);
}

fn fbinop(op: crate::ir::FBinOp) -> W<'static> {
    use crate::ir::FBinOp::*;
    match op {
        Add => W::F32Add,
        Sub => W::F32Sub,
        Mul => W::F32Mul,
        Div => W::F32Div,
    }
}

fn fbinop64(op: crate::ir::FBinOp) -> W<'static> {
    use crate::ir::FBinOp::*;
    match op {
        Add => W::F64Add,
        Sub => W::F64Sub,
        Mul => W::F64Mul,
        Div => W::F64Div,
    }
}

fn emit_vfp(f: &mut Body, op: &crate::ir::VfpOp) {
    use crate::ir::VfpOp::*;
    match op {
        Bin32 { op, rd, rn, rm } => {
            get_s_f32(f, *rn);
            get_s_f32(f, *rm);
            f.instruction(&fbinop(*op));
            set_s_f32(f, *rd);
        }
        MulAcc32 { rd, rn, rm, sub, neg } => {
            // rd = (-rd if neg else rd) +/- (rn * rm), non-fused.
            get_s_f32(f, *rd);
            if *neg {
                f.instruction(&W::F32Neg);
            }
            get_s_f32(f, *rn);
            get_s_f32(f, *rm);
            f.instruction(&W::F32Mul);
            f.instruction(if *sub { &W::F32Sub } else { &W::F32Add });
            set_s_f32(f, *rd);
        }
        NegMul32 { rd, rn, rm } => {
            get_s_f32(f, *rn);
            get_s_f32(f, *rm);
            f.instruction(&W::F32Mul);
            f.instruction(&W::F32Neg);
            set_s_f32(f, *rd);
        }
        Neg32 { rd, rm } => {
            get_s_f32(f, *rm);
            f.instruction(&W::F32Neg);
            set_s_f32(f, *rd);
        }
        Abs32 { rd, rm } => {
            get_s_f32(f, *rm);
            f.instruction(&W::F32Abs);
            set_s_f32(f, *rd);
        }
        Sqrt32 { rd, rm } => {
            get_s_f32(f, *rm);
            f.instruction(&W::F32Sqrt);
            set_s_f32(f, *rd);
        }
        Mov32 { rd, rm } => {
            // Raw bit copy (no float interpretation).
            f.instruction(&W::GlobalGet(abi::vfp_s_global(*rm)));
            f.instruction(&W::GlobalSet(abi::vfp_s_global(*rd)));
        }
        ScalarToCore { rt, s } => {
            f.instruction(&W::GlobalGet(abi::vfp_s_global(*s)));
            f.instruction(&W::GlobalSet(abi::reg_global(*rt as usize)));
        }
        CoreToScalar { s, rt } => {
            f.instruction(&W::GlobalGet(abi::reg_global(*rt as usize)));
            f.instruction(&W::GlobalSet(abi::vfp_s_global(*s)));
        }
        SetImmS { s, bits } => {
            f.instruction(&W::I32Const(*bits as i32));
            f.instruction(&W::GlobalSet(abi::vfp_s_global(*s)));
        }
        SetImmD { d, lo, hi } => {
            if (*d as usize) < abi::VFP_D_HI_FIRST {
                // Aliased low double: write the two S halves directly.
                f.instruction(&W::I32Const(*lo as i32));
                f.instruction(&W::GlobalSet(abi::vfp_s_global(2 * d)));
                f.instruction(&W::I32Const(*hi as i32));
                f.instruction(&W::GlobalSet(abi::vfp_s_global(2 * d + 1)));
            } else {
                // Upper-bank double: an i64 lane of the quad (set_d_bits does the RMW).
                let bits = ((*hi as u64) << 32) | (*lo as u64);
                f.instruction(&W::I64Const(bits as i64));
                set_d_bits(f, *d);
            }
        }
        Cmp32 { rn, rm } => emit_vfp_cmp(f, *rn, *rm),
        MrsNzcv => {
            // Copy FP flags -> integer NZCV.
            for flag in [abi::Flag::N, abi::Flag::Z, abi::Flag::C, abi::Flag::V] {
                f.instruction(&W::GlobalGet(abi::fp_flag_global(flag)));
                f.instruction(&W::GlobalSet(abi::flag_global(flag)));
            }
        }
        MrsFpscr { rt } => {
            // rt = (N<<31) | (Z<<30) | (C<<29) | (V<<28); other FPSCR bits zero.
            for (i, flag) in [abi::Flag::N, abi::Flag::Z, abi::Flag::C, abi::Flag::V].iter().enumerate() {
                f.instruction(&W::GlobalGet(abi::fp_flag_global(*flag)));
                f.instruction(&W::I32Const(31 - i as i32));
                f.instruction(&W::I32Shl);
                if i > 0 {
                    f.instruction(&W::I32Or);
                }
            }
            f.instruction(&W::GlobalSet(abi::reg_global(*rt as usize)));
        }
        CvtToInt { rd, rm, signed } => {
            // Round toward zero, saturating (matches ARM vcvt.{s,u}32.f32).
            get_s_f32(f, *rm);
            f.instruction(if *signed { &W::I32TruncSatF32S } else { &W::I32TruncSatF32U });
            f.instruction(&W::GlobalSet(abi::vfp_s_global(*rd)));
        }
        CvtFromInt { rd, rm, signed } => {
            f.instruction(&W::GlobalGet(abi::vfp_s_global(*rm)));
            f.instruction(if *signed { &W::F32ConvertI32S } else { &W::F32ConvertI32U });
            set_s_f32(f, *rd);
        }

        // --- Double precision (f64) ---
        Bin64 { op, rd, rn, rm } => {
            get_d_f64(f, *rn);
            get_d_f64(f, *rm);
            f.instruction(&fbinop64(*op));
            set_d_f64(f, *rd);
        }
        MulAcc64 { rd, rn, rm, sub, neg } => {
            get_d_f64(f, *rd);
            if *neg {
                f.instruction(&W::F64Neg);
            }
            get_d_f64(f, *rn);
            get_d_f64(f, *rm);
            f.instruction(&W::F64Mul);
            f.instruction(if *sub { &W::F64Sub } else { &W::F64Add });
            set_d_f64(f, *rd);
        }
        NegMul64 { rd, rn, rm } => {
            get_d_f64(f, *rn);
            get_d_f64(f, *rm);
            f.instruction(&W::F64Mul);
            f.instruction(&W::F64Neg);
            set_d_f64(f, *rd);
        }
        Neg64 { rd, rm } => {
            get_d_f64(f, *rm);
            f.instruction(&W::F64Neg);
            set_d_f64(f, *rd);
        }
        Abs64 { rd, rm } => {
            get_d_f64(f, *rm);
            f.instruction(&W::F64Abs);
            set_d_f64(f, *rd);
        }
        Sqrt64 { rd, rm } => {
            get_d_f64(f, *rm);
            f.instruction(&W::F64Sqrt);
            set_d_f64(f, *rd);
        }
        Mov64 { rd, rm } => {
            // Raw 64-bit copy (no float interpretation).
            get_d_bits(f, *rm);
            set_d_bits(f, *rd);
        }
        Cmp64 { rn, rm } => emit_vfp_cmp64(f, *rn, *rm),
        CvtFixed { reg, to_fixed, signed, bits, frac } => {
            use crate::ir::VfpReg::{D, S};
            // A power of two scales exactly in either width, so the one rounding is the
            // conversion's own, as on the device.
            let scale = if *to_fixed { (*frac as f64).exp2() } else { (-(*frac as f64)).exp2() };
            if *to_fixed {
                match reg {
                    S(n) => {
                        get_s_f32(f, *n);
                        f.instruction(&W::F32Const((scale as f32).into()));
                        f.instruction(&W::F32Mul);
                        f.instruction(if *signed { &W::I32TruncSatF32S } else { &W::I32TruncSatF32U });
                    }
                    D(n) => {
                        get_d_f64(f, *n);
                        f.instruction(&W::F64Const(scale.into()));
                        f.instruction(&W::F64Mul);
                        f.instruction(if *signed { &W::I32TruncSatF64S } else { &W::I32TruncSatF64U });
                    }
                }
                if *bits == 16 {
                    // Clamp the 32-bit result into the 16-bit range: `min` then `max`.
                    let (lo, hi) = if *signed { (-0x8000, 0x7fff) } else { (0, 0xffff) };
                    let (lt, gt) = if *signed { (W::I32LtS, W::I32GtS) } else { (W::I32LtU, W::I32GtU) };
                    for (bound, keep) in [(hi, lt), (lo, gt)] {
                        f.instruction(&W::LocalTee(L_T0));
                        f.instruction(&W::I32Const(bound));
                        f.instruction(&W::LocalGet(L_T0));
                        f.instruction(&W::I32Const(bound));
                        f.instruction(&keep);
                        f.instruction(&W::Select);
                    }
                }
                match reg {
                    S(n) => {
                        f.instruction(&W::GlobalSet(abi::vfp_s_global(*n)));
                    }
                    D(n) => {
                        f.instruction(if *signed { &W::I64ExtendI32S } else { &W::I64ExtendI32U });
                        set_d_bits(f, *n);
                    }
                }
                return;
            }
            match reg {
                S(n) => {
                    f.instruction(&W::GlobalGet(abi::vfp_s_global(*n)));
                }
                D(n) => {
                    get_d_bits(f, *n);
                    f.instruction(&W::I32WrapI64);
                }
            }
            if *bits == 16 {
                if *signed {
                    f.instruction(&W::I32Extend16S);
                } else {
                    f.instruction(&W::I32Const(0xffff));
                    f.instruction(&W::I32And);
                }
            }
            match reg {
                S(n) => {
                    f.instruction(if *signed { &W::F32ConvertI32S } else { &W::F32ConvertI32U });
                    f.instruction(&W::F32Const((scale as f32).into()));
                    f.instruction(&W::F32Mul);
                    set_s_f32(f, *n);
                }
                D(n) => {
                    f.instruction(if *signed { &W::F64ConvertI32S } else { &W::F64ConvertI32U });
                    f.instruction(&W::F64Const(scale.into()));
                    f.instruction(&W::F64Mul);
                    set_d_f64(f, *n);
                }
            }
        }
        CvtF64FromInt { d, s, signed } => {
            f.instruction(&W::GlobalGet(abi::vfp_s_global(*s)));
            f.instruction(if *signed { &W::F64ConvertI32S } else { &W::F64ConvertI32U });
            set_d_f64(f, *d);
        }
        CvtIntFromF64 { s, d, signed } => {
            get_d_f64(f, *d);
            f.instruction(if *signed { &W::I32TruncSatF64S } else { &W::I32TruncSatF64U });
            f.instruction(&W::GlobalSet(abi::vfp_s_global(*s)));
        }
        CvtF64FromF32 { d, s } => {
            get_s_f32(f, *s);
            f.instruction(&W::F64PromoteF32);
            set_d_f64(f, *d);
        }
        CvtF32FromF64 { s, d } => {
            get_d_f64(f, *d);
            f.instruction(&W::F32DemoteF64);
            set_s_f32(f, *s);
        }
        CvtF32FromHalf { sd, sm, top } => {
            // IEEE f16 -> f32, branchless (Giesen): scale the exponent/mantissa bits by
            // a float multiply, force the exponent for inf/NaN, then splice the sign.
            // Magic 0x7780_0000 = 2^112 (the f16->f32 exponent bias difference); the
            // inf/NaN threshold 0x4780_0000 = 65536.0.
            const MAGIC: i32 = 0x7780_0000u32 as i32;
            const INF_NAN_THRESHOLD: i32 = 0x4780_0000u32 as i32;
            // h = the selected 16-bit half of sm, in the low bits (rest zero).
            f.instruction(&W::GlobalGet(abi::vfp_s_global(*sm)));
            if *top {
                f.instruction(&W::I32Const(16));
                f.instruction(&W::I32ShrU);
            } else {
                f.instruction(&W::I32Const(0xffff));
                f.instruction(&W::I32And);
            }
            f.instruction(&W::LocalSet(L_T1)); // h
            // o.u = bits( f32((h & 0x7fff) << 13) * 2^112 )
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Const(0x7fff));
            f.instruction(&W::I32And);
            f.instruction(&W::I32Const(13));
            f.instruction(&W::I32Shl);
            f.instruction(&W::F32ReinterpretI32);
            f.instruction(&W::I32Const(MAGIC));
            f.instruction(&W::F32ReinterpretI32);
            f.instruction(&W::F32Mul);
            f.instruction(&W::I32ReinterpretF32);
            f.instruction(&W::LocalSet(L_T0)); // o.u
            // result = o.u | (o.u >=u threshold ? 0x7f80_0000 : 0) | sign
            f.instruction(&W::LocalGet(L_T0));
            // inf/NaN mask:
            f.instruction(&W::I32Const(0));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Const(INF_NAN_THRESHOLD));
            f.instruction(&W::I32GeU);
            f.instruction(&W::I32Sub); // 0 - cond = 0 or 0xffff_ffff
            f.instruction(&W::I32Const(0x7f80_0000u32 as i32));
            f.instruction(&W::I32And);
            f.instruction(&W::I32Or);
            // sign = (h & 0x8000) << 16:
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Const(0x8000));
            f.instruction(&W::I32And);
            f.instruction(&W::I32Const(16));
            f.instruction(&W::I32Shl);
            f.instruction(&W::I32Or);
            f.instruction(&W::GlobalSet(abi::vfp_s_global(*sd)));
        }
        CvtHalfFromF32 { sd, sm, top } => {
            // f32 -> f16 (RNE) into ONE 16-bit half of S`sd`; the other half is kept, as the
            // architecture specifies for `vcvtb`/`vcvtt`. The rounding is the vector
            // narrow's own, on a splat, so scalar and NEON cannot disagree.
            f.instruction(&W::GlobalGet(abi::vfp_s_global(*sm)));
            f.instruction(&W::I32x4Splat);
            f32x4_to_f16_lanes(f);
            f.instruction(&W::I32x4ExtractLane(0));
            f.instruction(&W::I32Const(0xffff));
            f.instruction(&W::I32And);
            if *top {
                f.instruction(&W::I32Const(16));
                f.instruction(&W::I32Shl);
            }
            f.instruction(&W::GlobalGet(abi::vfp_s_global(*sd)));
            f.instruction(&W::I32Const(if *top { 0x0000_ffff } else { 0xffff_0000u32 as i32 }));
            f.instruction(&W::I32And);
            f.instruction(&W::I32Or);
            f.instruction(&W::GlobalSet(abi::vfp_s_global(*sd)));
        }
        DoubleToCore { rt, rt2, d } => {
            get_d_bits(f, *d);
            f.instruction(&W::LocalTee(L_D64));
            f.instruction(&W::I32WrapI64); // low 32 -> rt
            f.instruction(&W::GlobalSet(abi::reg_global(*rt as usize)));
            f.instruction(&W::LocalGet(L_D64));
            f.instruction(&W::I64Const(32));
            f.instruction(&W::I64ShrU);
            f.instruction(&W::I32WrapI64); // high 32 -> rt2
            f.instruction(&W::GlobalSet(abi::reg_global(*rt2 as usize)));
        }
        CoreToDouble { d, rt, rt2 } => {
            f.instruction(&W::GlobalGet(abi::reg_global(*rt2 as usize)));
            f.instruction(&W::I64ExtendI32U);
            f.instruction(&W::I64Const(32));
            f.instruction(&W::I64Shl);
            f.instruction(&W::GlobalGet(abi::reg_global(*rt as usize)));
            f.instruction(&W::I64ExtendI32U);
            f.instruction(&W::I64Or);
            set_d_bits(f, *d);
        }
    }
}

/// Set the FP condition flags from comparing D`rn` against D`rm` (or `+0.0`), the
/// f64 twin of [`emit_vfp_cmp`]. N=less, Z=equal, C=not-less, V=unordered.
fn emit_vfp_cmp64(f: &mut Body, rn: u8, rm: Option<u8>) {
    let push_b = |f: &mut Body| match rm {
        Some(m) => get_d_f64(f, m),
        None => {
            f.instruction(&W::F64Const(0.0f64.into()));
        }
    };
    get_d_f64(f, rn);
    push_b(f);
    f.instruction(&W::F64Lt);
    f.instruction(&W::GlobalSet(abi::fp_flag_global(abi::Flag::N)));
    get_d_f64(f, rn);
    push_b(f);
    f.instruction(&W::F64Eq);
    f.instruction(&W::GlobalSet(abi::fp_flag_global(abi::Flag::Z)));
    get_d_f64(f, rn);
    push_b(f);
    f.instruction(&W::F64Lt);
    f.instruction(&W::I32Eqz);
    f.instruction(&W::GlobalSet(abi::fp_flag_global(abi::Flag::C)));
    get_d_f64(f, rn);
    get_d_f64(f, rn);
    f.instruction(&W::F64Ne);
    push_b(f);
    push_b(f);
    f.instruction(&W::F64Ne);
    f.instruction(&W::I32Or);
    f.instruction(&W::GlobalSet(abi::fp_flag_global(abi::Flag::V)));
}

/// Set the FP condition flags (FPSCR N,Z,C,V) from comparing S`rn` against S`rm`
/// (or +0.0 when `rm` is `None`). N=less, Z=equal, C=not-less, V=unordered.
fn emit_vfp_cmp(f: &mut Body, rn: u8, rm: Option<u8>) {
    let push_b = |f: &mut Body| match rm {
        Some(m) => get_s_f32(f, m),
        None => {
            f.instruction(&W::F32Const(0.0f32.into()));
        }
    };
    // N = (a < b)
    get_s_f32(f, rn);
    push_b(f);
    f.instruction(&W::F32Lt);
    f.instruction(&W::GlobalSet(abi::fp_flag_global(abi::Flag::N)));
    // Z = (a == b)
    get_s_f32(f, rn);
    push_b(f);
    f.instruction(&W::F32Eq);
    f.instruction(&W::GlobalSet(abi::fp_flag_global(abi::Flag::Z)));
    // C = !(a < b)
    get_s_f32(f, rn);
    push_b(f);
    f.instruction(&W::F32Lt);
    f.instruction(&W::I32Eqz);
    f.instruction(&W::GlobalSet(abi::fp_flag_global(abi::Flag::C)));
    // V = unordered = (a != a) | (b != b)
    get_s_f32(f, rn);
    get_s_f32(f, rn);
    f.instruction(&W::F32Ne);
    push_b(f);
    push_b(f);
    f.instruction(&W::F32Ne);
    f.instruction(&W::I32Or);
    f.instruction(&W::GlobalSet(abi::fp_flag_global(abi::Flag::V)));
}

/// One VFP register <-> memory transfer. S = 4-byte raw i32; D = 8-byte raw i64.
fn emit_vfp_mem(
    f: &mut Body,
    reg: crate::ir::VfpReg,
    addr: &Value,
    load: bool,
    base: u32,
    func_addr: u32,
) {
    use crate::ir::VfpReg::*;
    // A VFP store is one of the two forms the store watchpoint used to be blind to. Each
    // statement carries ONE register, so the written extent is exactly its width.
    if !load {
        warn_watch_store_vector_predicate("VFP");
    }
    match reg {
        S(n) => {
            if load {
                emit_addr(f, addr, base);
                if let Some(w) = watch_read_addr() {
                    // Read watchpoint over VFP single loads too (analog/float fields are
                    // read via `vldr`, invisible to the integer-load watch).
                    f.instruction(&W::LocalTee(L_T0));
                    f.instruction(&W::I32Load(mem_arg()));
                    emit_read_watch_check(f, w, base);
                    f.instruction(&W::GlobalSet(abi::vfp_s_global(n)));
                    return;
                }
                f.instruction(&W::I32Load(mem_arg()));
                f.instruction(&W::GlobalSet(abi::vfp_s_global(n)));
            } else {
                emit_addr(f, addr, base);
                if watch_store_addr().is_some() {
                    f.instruction(&W::LocalTee(L_T0));
                    emit_watch_store_range(f, base, 4, func_addr);
                }
                emit_dirty_mark(f, L_DIRTY);
                f.instruction(&W::GlobalGet(abi::vfp_s_global(n)));
                f.instruction(&W::I32Store(mem_arg()));
            }
        }
        D(n) => {
            if load {
                emit_addr(f, addr, base);
                // A 64-bit load is a read like any other - see `emit_read_watch_check_addr_only`
                // for what its absence here cost.
                if let Some(w) = watch_read_addr() {
                    // The test runs BEFORE the load, so nothing but the i32 address is ever
                    // held on the stack across it. Holding the loaded i64 there instead was
                    // tried and produced a guest MemoryOutOfBounds far from any watched
                    // address - a diagnostic breaking the run it was measuring.
                    f.instruction(&W::LocalTee(L_T0));
                    emit_read_watch_check_addr_only(f, w, base);
                    f.instruction(&W::I64Load(mem_arg()));
                    set_d_bits(f, n);
                    return;
                }
                f.instruction(&W::I64Load(mem_arg()));
                set_d_bits(f, n);
            } else {
                emit_addr(f, addr, base);
                if watch_store_addr().is_some() {
                    f.instruction(&W::LocalTee(L_T0));
                    emit_watch_store_range(f, base, 8, func_addr);
                }
                emit_dirty_mark(f, L_DIRTY);
                get_d_bits(f, n);
                f.instruction(&W::I64Store(mem_arg()));
            }
        }
    }
}

// --- NEON data-processing emission ----------------------------------------
//
// Every NEON operand is materialized as a wasm `v128`; a `D` register uses the low
// 64 bits. The register banks are handled by `neon_get`/`neon_set` (see the model
// in `abi`): the upper bank Q8..Q15 are `v128` globals accessed directly, the low
// bank is assembled from / scattered to the `s` globals. The widening family maps
// onto the wasm `extend_low` / `extmul_low` / `extadd_pairwise` primitives, which
// widen the low 64 bits of a `v128` - exactly the NEON long/wide semantics.

/// Push NEON register `reg` as a `v128` (a `D` lands in the low 64 bits).
/// `vshl.s64`/`vshl.u64` by register: each 64-bit lane of `src` shifted by the signed low
/// byte of the matching `amt` lane - left for a positive amount, right for a negative one
/// (arithmetic when signed), and a shift of 64 or more leaves 0 (or the sign, shifting right
/// signed). The same per-lane walk as the narrower forms, on `i64`: wasm SIMD has no
/// variable per-lane shift at any width. A D-register operand uses lane 0; lane 1 is
/// computed and discarded by the D write.
///
/// MEASURED need: a retail title's bit-stream reader (`vshl.u64 d1, d0, d1` building a
/// mask) - refused as unsupported, its block trapped as soon as a new game started.
fn emit_shift_reg_64(
    f: &mut Body,
    signed: bool,
    dst: crate::ir::NeonReg,
    src: crate::ir::NeonReg,
    amt: crate::ir::NeonReg,
) {
    neon_get(f, src);
    f.instruction(&W::LocalSet(L_V128A));
    neon_get(f, amt);
    f.instruction(&W::LocalSet(L_V128B));
    neon_get(f, src);
    f.instruction(&W::LocalSet(L_V128C)); // result accumulator, lanes overwritten below
    for k in 0..2u8 {
        // s = sign-extended low byte of amt lane k.
        f.instruction(&W::LocalGet(L_V128B));
        f.instruction(&W::I64x2ExtractLane(k));
        f.instruction(&W::I32WrapI64);
        f.instruction(&W::I32Const(24));
        f.instruction(&W::I32Shl);
        f.instruction(&W::I32Const(24));
        f.instruction(&W::I32ShrS);
        f.instruction(&W::LocalSet(L_T0));
        f.instruction(&W::LocalGet(L_V128A));
        f.instruction(&W::I64x2ExtractLane(k));
        f.instruction(&W::LocalSet(L_D64)); // x
        f.instruction(&W::LocalGet(L_V128C));
        f.instruction(&W::LocalGet(L_T0));
        f.instruction(&W::I32Const(0));
        f.instruction(&W::I32GeS);
        f.instruction(&W::If(BlockType::Result(ValType::I64)));
        {
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Const(64));
            f.instruction(&W::I32GeS);
            f.instruction(&W::If(BlockType::Result(ValType::I64)));
            f.instruction(&W::I64Const(0));
            f.instruction(&W::Else);
            f.instruction(&W::LocalGet(L_D64));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I64ExtendI32U);
            f.instruction(&W::I64Shl);
            f.instruction(&W::End);
        }
        f.instruction(&W::Else);
        {
            f.instruction(&W::I32Const(0));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Sub);
            f.instruction(&W::LocalSet(L_T2)); // r = -s
            f.instruction(&W::LocalGet(L_T2));
            f.instruction(&W::I32Const(64));
            f.instruction(&W::I32GeS);
            f.instruction(&W::If(BlockType::Result(ValType::I64)));
            if signed {
                f.instruction(&W::LocalGet(L_D64));
                f.instruction(&W::I64Const(63));
                f.instruction(&W::I64ShrS);
            } else {
                f.instruction(&W::I64Const(0));
            }
            f.instruction(&W::Else);
            f.instruction(&W::LocalGet(L_D64));
            f.instruction(&W::LocalGet(L_T2));
            f.instruction(&W::I64ExtendI32U);
            f.instruction(&if signed { W::I64ShrS } else { W::I64ShrU });
            f.instruction(&W::End);
        }
        f.instruction(&W::End);
        f.instruction(&W::I64x2ReplaceLane(k));
        f.instruction(&W::LocalSet(L_V128C));
    }
    f.instruction(&W::LocalGet(L_V128C));
    neon_set(f, dst);
}

/// The lane extract (sign- or zero-extending) and replace for `bits`-wide elements, 8 to 32.
fn lane_ops(bits: u8, signed: bool, k: u8) -> (W<'static>, W<'static>) {
    match (bits, signed) {
        (8, true) => (W::I8x16ExtractLaneS(k), W::I8x16ReplaceLane(k)),
        (8, false) => (W::I8x16ExtractLaneU(k), W::I8x16ReplaceLane(k)),
        (16, true) => (W::I16x8ExtractLaneS(k), W::I16x8ReplaceLane(k)),
        (16, false) => (W::I16x8ExtractLaneU(k), W::I16x8ReplaceLane(k)),
        _ => (W::I32x4ExtractLane(k), W::I32x4ReplaceLane(k)),
    }
}

/// Clamp the i64 in `L_D64` into the range of a `bits`-wide element, in place.
fn emit_clamp_d64(f: &mut Body, bits: u8, signed: bool) {
    let (lo, hi) = if signed {
        (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
    } else {
        (0, (1i64 << bits) - 1)
    };
    // `select` keeps the bound when the value is past it. Unsigned has no low side to clamp.
    let sides = [(hi, if signed { W::I64GtS } else { W::I64GtU }), (lo, W::I64LtS)];
    for (bound, past) in sides.iter().take(if signed { 2 } else { 1 }) {
        f.instruction(&W::I64Const(*bound));
        f.instruction(&W::LocalGet(L_D64));
        f.instruction(&W::LocalGet(L_D64));
        f.instruction(&W::I64Const(*bound));
        f.instruction(past);
        f.instruction(&W::Select);
        f.instruction(&W::LocalSet(L_D64));
    }
}

/// `vqshl`/`vrshl`/`vqrshl` by register, elements of 8 to 32 bits: each lane of `src` shifted by
/// the signed low byte of the matching `amt` lane, saturating on the way up (`sat`) and rounding
/// on the way down (`round`).
///
/// Per lane over `i64`, which holds every intermediate exactly once the amount is limited: a
/// left shift past 32 of a value that fits in 32 bits has already lost (or saturated) everything
/// a shift of 32 does, and a right shift past 40 leaves what a shift of 40 leaves.
fn emit_shift_reg_round_sat(
    f: &mut Body,
    sat: bool,
    round: bool,
    ty: crate::ir::NeonType,
    dst: crate::ir::NeonReg,
    src: crate::ir::NeonReg,
    amt: crate::ir::NeonReg,
) {
    neon_get(f, src);
    f.instruction(&W::LocalSet(L_V128A));
    neon_get(f, amt);
    f.instruction(&W::LocalSet(L_V128B));
    f.instruction(&W::LocalGet(L_V128A));
    f.instruction(&W::LocalSet(L_V128C)); // result accumulator, lanes overwritten below
    let lanes = if matches!(dst, crate::ir::NeonReg::D(_)) { 64 } else { 128 } / ty.bits;
    for k in 0..lanes {
        let (extract, replace) = lane_ops(ty.bits, ty.signed, k);
        f.instruction(&W::LocalGet(L_V128B));
        f.instruction(&lane_ops(ty.bits, false, k).0);
        f.instruction(&W::I32Extend8S);
        f.instruction(&W::LocalSet(L_T0)); // s
        f.instruction(&W::LocalGet(L_V128A));
        f.instruction(&extract);
        f.instruction(&if ty.signed { W::I64ExtendI32S } else { W::I64ExtendI32U });
        f.instruction(&W::LocalSet(L_D64)); // x
        f.instruction(&W::LocalGet(L_T0));
        f.instruction(&W::I32Const(0));
        f.instruction(&W::I32GeS);
        f.instruction(&W::If(BlockType::Empty));
        {
            // x << min(s, 32)
            f.instruction(&W::LocalGet(L_D64));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Const(32));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Const(32));
            f.instruction(&W::I32LtS);
            f.instruction(&W::Select);
            f.instruction(&W::I64ExtendI32U);
            f.instruction(&W::I64Shl);
            f.instruction(&W::LocalSet(L_D64));
            if sat {
                emit_clamp_d64(f, ty.bits, ty.signed);
            }
        }
        f.instruction(&W::Else);
        {
            // r = min(-s, 40); (x + (round ? 1 << (r - 1) : 0)) >> r
            f.instruction(&W::I32Const(0));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Sub);
            f.instruction(&W::LocalTee(L_T0));
            f.instruction(&W::I32Const(40));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Const(40));
            f.instruction(&W::I32LtS);
            f.instruction(&W::Select);
            f.instruction(&W::LocalSet(L_T0));
            f.instruction(&W::LocalGet(L_D64));
            if round {
                f.instruction(&W::I64Const(1));
                f.instruction(&W::LocalGet(L_T0));
                f.instruction(&W::I32Const(1));
                f.instruction(&W::I32Sub);
                f.instruction(&W::I64ExtendI32U);
                f.instruction(&W::I64Shl);
                f.instruction(&W::I64Add);
            }
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I64ExtendI32U);
            f.instruction(&if ty.signed { W::I64ShrS } else { W::I64ShrU });
            f.instruction(&W::LocalSet(L_D64));
        }
        f.instruction(&W::End);
        f.instruction(&W::LocalGet(L_V128C));
        f.instruction(&W::LocalGet(L_D64));
        f.instruction(&W::I32WrapI64);
        f.instruction(&replace);
        f.instruction(&W::LocalSet(L_V128C));
    }
    f.instruction(&W::LocalGet(L_V128C));
    neon_set(f, dst);
}

/// `vqdmulh`/`vqrdmulh`: see [`crate::ir::NeonStmt::MulHigh`].
fn emit_mul_high(
    f: &mut Body,
    round: bool,
    bits: u8,
    dst: crate::ir::NeonReg,
    a: crate::ir::NeonReg,
    b: crate::ir::NeonReg,
    lane: Option<u8>,
) {
    neon_get(f, a);
    f.instruction(&W::LocalSet(L_V128A));
    neon_get(f, b);
    if let Some(l) = lane {
        f.instruction(&lane_ops(bits, false, l).0);
        f.instruction(&if bits == 16 { W::I16x8Splat } else { W::I32x4Splat });
    }
    f.instruction(&W::LocalSet(L_V128B));
    if bits == 16 {
        if round {
            // Exactly this operation: `(a * b + 0x4000) >> 15`, saturated.
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::LocalGet(L_V128B));
            f.instruction(&W::I16x8Q15MulrSatS);
        } else {
            for widen in [W::I32x4ExtMulLowI16x8S, W::I32x4ExtMulHighI16x8S] {
                f.instruction(&W::LocalGet(L_V128A));
                f.instruction(&W::LocalGet(L_V128B));
                f.instruction(&widen);
                f.instruction(&W::I32Const(15));
                f.instruction(&W::I32x4ShrS);
            }
            f.instruction(&W::I16x8NarrowI32x4S);
        }
        neon_set(f, dst);
        return;
    }
    // 32-bit lanes through i64, where the product is exact: `(a * b [+ 2^30]) >> 31`, clamped.
    f.instruction(&W::LocalGet(L_V128A));
    f.instruction(&W::LocalSet(L_V128C));
    let lanes = if matches!(dst, crate::ir::NeonReg::D(_)) { 2 } else { 4 };
    for k in 0..lanes {
        for v in [L_V128A, L_V128B] {
            f.instruction(&W::LocalGet(v));
            f.instruction(&W::I32x4ExtractLane(k));
            f.instruction(&W::I64ExtendI32S);
        }
        f.instruction(&W::I64Mul);
        if round {
            f.instruction(&W::I64Const(1 << 30));
            f.instruction(&W::I64Add);
        }
        f.instruction(&W::I64Const(31));
        f.instruction(&W::I64ShrS);
        f.instruction(&W::LocalSet(L_D64));
        emit_clamp_d64(f, 32, true);
        f.instruction(&W::LocalGet(L_V128C));
        f.instruction(&W::LocalGet(L_D64));
        f.instruction(&W::I32WrapI64);
        f.instruction(&W::I32x4ReplaceLane(k));
        f.instruction(&W::LocalSet(L_V128C));
    }
    f.instruction(&W::LocalGet(L_V128C));
    neon_set(f, dst);
}

/// Push the lanewise product of two `i8` vectors, which wasm has no instruction for: multiply
/// into 16-bit lanes and keep each low byte.
fn emit_mul_i8(f: &mut Body, a: crate::ir::NeonReg, b: crate::ir::NeonReg) {
    neon_get(f, a);
    f.instruction(&W::LocalSet(L_V128A));
    neon_get(f, b);
    f.instruction(&W::LocalSet(L_V128B));
    for widen in [W::I16x8ExtMulLowI8x16U, W::I16x8ExtMulHighI8x16U] {
        f.instruction(&W::LocalGet(L_V128A));
        f.instruction(&W::LocalGet(L_V128B));
        f.instruction(&widen);
    }
    f.instruction(&W::I8x16Shuffle([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]));
}

fn neon_get(f: &mut Body, reg: crate::ir::NeonReg) {
    use crate::ir::NeonReg::*;
    match reg {
        Q(k) => {
            if (k as usize) >= abi::VFP_Q_HI_FIRST {
                f.instruction(&W::GlobalGet(abi::vfp_qhi_global(k)));
            } else if nq_on(f, k) {
                // Low bank inside a cached run: the quad is in (or goes into) its local.
                nq_load(f, k);
                f.instruction(&W::LocalGet(nq_local(k)));
            } else {
                // Low bank: assemble the quad from its four aliased S registers.
                let s = 4 * k;
                f.instruction(&W::GlobalGet(abi::vfp_s_global(s)));
                f.instruction(&W::I32x4Splat);
                f.instruction(&W::GlobalGet(abi::vfp_s_global(s + 1)));
                f.instruction(&W::I32x4ReplaceLane(1));
                f.instruction(&W::GlobalGet(abi::vfp_s_global(s + 2)));
                f.instruction(&W::I32x4ReplaceLane(2));
                f.instruction(&W::GlobalGet(abi::vfp_s_global(s + 3)));
                f.instruction(&W::I32x4ReplaceLane(3));
            }
        }
        D(n) => {
            get_d_bits(f, n);
            f.instruction(&W::I64x2Splat);
        }
    }
}

/// IEEE f32 -> f16, round-to-nearest-even, on four lanes at once and branchless (Giesen
/// float_to_half_fast3_rtne, restated in SIMD). Expects the four f32 lanes' BITS on the
/// stack and leaves an i32x4 whose low 16 bits per lane are the halves. Shared by the NEON
/// `vcvt.f16.f32` and the scalar VFP `vcvtb/vcvtt.f16.f32` (lane 0 of a splat) so the two
/// cannot round differently. Uses `L_V128A..C`.
fn f32x4_to_f16_lanes(f: &mut Body) {
    const F16MAX: i32 = 0x4780_0000u32 as i32; // (127 + 16) << 23, overflows a half
    const F32INFTY: i32 = 0x7f80_0000u32 as i32; // 255 << 23, above it is NaN
    const DENORM_CUTOFF: i32 = 0x3880_0000u32 as i32; // 113 << 23, below it is subnormal
    const DENORM_MAGIC: i32 = 0x3f00_0000u32 as i32; // 126 << 23, which is 0.5f
    const EXP_REBIAS: i32 = 0xc800_0000u32 as i32; // (15 - 127) << 23
    const SIGN_BIT: i32 = 0x8000_0000u32 as i32;

    // a = |x| bits, kept in A; the sign is spliced back in at the end.
    f.instruction(&W::LocalTee(L_V128C)); // x, for the sign
    f.instruction(&W::I32Const(!SIGN_BIT));
    f.instruction(&W::I32x4Splat);
    f.instruction(&W::V128And);
    f.instruction(&W::LocalSet(L_V128A)); // a

    // --- candidate 1: inf/NaN. A NaN keeps a payload bit so it stays a NaN
    // rather than becoming an infinity.
    f.instruction(&W::I32Const(0x7e00));
    f.instruction(&W::I32x4Splat);
    f.instruction(&W::I32Const(0x7c00));
    f.instruction(&W::I32x4Splat);
    f.instruction(&W::LocalGet(L_V128A));
    f.instruction(&W::I32Const(F32INFTY));
    f.instruction(&W::I32x4Splat);
    f.instruction(&W::I32x4GtU); // a > infinity, so it is a NaN
    f.instruction(&W::V128Bitselect);
    f.instruction(&W::LocalSet(L_V128B)); // the inf/NaN candidate

    // --- candidate 2: normal. `mant_odd` is the round-to-EVEN tie-break.
    f.instruction(&W::LocalGet(L_V128A));
    f.instruction(&W::I32Const(EXP_REBIAS));
    f.instruction(&W::I32x4Splat);
    f.instruction(&W::I32x4Add);
    f.instruction(&W::I32Const(0xfff));
    f.instruction(&W::I32x4Splat);
    f.instruction(&W::I32x4Add);
    f.instruction(&W::LocalGet(L_V128A));
    f.instruction(&W::I32Const(13));
    f.instruction(&W::I32x4ShrU);
    f.instruction(&W::I32Const(1));
    f.instruction(&W::I32x4Splat);
    f.instruction(&W::V128And); // mant_odd
    f.instruction(&W::I32x4Add);
    f.instruction(&W::I32Const(13));
    f.instruction(&W::I32x4ShrU);

    // --- candidate 3: subnormal, by adding 0.5f and taking the difference of the
    // bit patterns. Zero falls out of it correctly, since 0.5f - 0.5f is 0.
    f.instruction(&W::LocalGet(L_V128A));
    f.instruction(&W::I32Const(DENORM_MAGIC));
    f.instruction(&W::I32x4Splat);
    f.instruction(&W::F32x4Add);
    f.instruction(&W::I32Const(DENORM_MAGIC));
    f.instruction(&W::I32x4Splat);
    f.instruction(&W::I32x4Sub);
    // `bitselect` keeps the FIRST-pushed vector where the mask bit is 1, and the
    // normal candidate was pushed first - so the mask is the NORMAL condition,
    // `a >= cutoff`, and the subnormal one is what is left.
    f.instruction(&W::LocalGet(L_V128A));
    f.instruction(&W::I32Const(DENORM_CUTOFF));
    f.instruction(&W::I32x4Splat);
    f.instruction(&W::I32x4GeU);
    f.instruction(&W::V128Bitselect); // normal where at or above the cutoff

    // --- inf/NaN wins over both, wherever a reaches the half's maximum. Same
    // rule as above: the finite result was pushed first, so the mask is the
    // FINITE condition and the inf/NaN candidate is what is left.
    f.instruction(&W::LocalGet(L_V128B));
    f.instruction(&W::LocalGet(L_V128A));
    f.instruction(&W::I32Const(F16MAX));
    f.instruction(&W::I32x4Splat);
    f.instruction(&W::I32x4GeU);
    f.instruction(&W::V128Not);
    f.instruction(&W::V128Bitselect);

    // The sign, back in at bit 15 of each lane.
    f.instruction(&W::LocalGet(L_V128C));
    f.instruction(&W::I32Const(SIGN_BIT));
    f.instruction(&W::I32x4Splat);
    f.instruction(&W::V128And);
    f.instruction(&W::I32Const(16));
    f.instruction(&W::I32x4ShrU);
    f.instruction(&W::V128Or);

}

/// Push a 16-byte `vtbl` table half: the low 8 bytes of D`lo` followed by the low 8
/// bytes of D`lo+1`, or by ZEROS when the table does not have that second register.
///
/// The zero padding is not a convenience - it is what makes one `i8x16.swizzle` produce
/// vtbl's out-of-range rule for an odd-length table: an index of 8..15 into a
/// one-register table must read zero, and it does, because those bytes ARE zero.
fn neon_table_half(f: &mut Body, lo: u8, has_hi: bool) {
    neon_get(f, crate::ir::NeonReg::D(lo));
    if has_hi {
        neon_get(f, crate::ir::NeonReg::D(lo + 1));
    } else {
        f.instruction(&W::V128Const(0));
    }
    // `neon_get(D)` splats the doubleword across both halves, so byte i of each source
    // sits at index i; take 0..7 of the first and 0..7 of the second.
    let mut mask = [0u8; 16];
    for i in 0..8u8 {
        mask[i as usize] = i;
        mask[i as usize + 8] = 16 + i;
    }
    f.instruction(&W::I8x16Shuffle(mask));
}

/// Store the `v128` on the stack into NEON register `reg`. A `Q` writes all 128
/// bits; a `D` writes only the low 64 (leaving the sibling half of an upper-bank
/// quad intact). Uses the `L_V128A` scratch to fan a low-bank quad out to its S
/// halves (safe: any staged operands are already consumed by this point).
fn neon_set(f: &mut Body, reg: crate::ir::NeonReg) {
    use crate::ir::NeonReg::*;
    match reg {
        Q(k) => {
            if (k as usize) >= abi::VFP_Q_HI_FIRST {
                f.instruction(&W::GlobalSet(abi::vfp_qhi_global(k)));
            } else if nq_on(f, k) {
                // Low bank inside a cached run: the whole quad is replaced, so nothing
                // needs gathering first - the local simply takes the value and owes a
                // write-back.
                f.instruction(&W::LocalSet(nq_local(k)));
                f.nq[k as usize] = NqState::Dirty;
                f.nq_dirty[k as usize] = 0b11;
            } else {
                let s = 4 * k;
                f.instruction(&W::LocalSet(L_V128A));
                for lane in 0..4u8 {
                    f.instruction(&W::LocalGet(L_V128A));
                    f.instruction(&W::I32x4ExtractLane(lane));
                    f.instruction(&W::GlobalSet(abi::vfp_s_global(s + lane)));
                }
            }
        }
        D(n) => {
            f.instruction(&W::I64x2ExtractLane(0));
            set_d_bits(f, n);
        }
    }
}

/// Lanewise `i{bits}x{n}.add`.
fn simd_add(bits: u8) -> W<'static> {
    match bits {
        8 => W::I8x16Add,
        16 => W::I16x8Add,
        32 => W::I32x4Add,
        64 => W::I64x2Add,
        _ => unreachable!("neon add width {bits}"),
    }
}

/// Lanewise `i{bits}x{n}.sub`.
fn simd_sub(bits: u8) -> W<'static> {
    match bits {
        8 => W::I8x16Sub,
        16 => W::I16x8Sub,
        32 => W::I32x4Sub,
        64 => W::I64x2Sub,
        _ => unreachable!("neon sub width {bits}"),
    }
}

/// Lanewise `i{bits}x{n}.mul` (undefined for 8-bit: wasm has no `i8x16.mul`).
fn simd_mul(bits: u8) -> W<'static> {
    match bits {
        16 => W::I16x8Mul,
        32 => W::I32x4Mul,
        64 => W::I64x2Mul,
        _ => unreachable!("neon mul width {bits}"),
    }
}

/// Lanewise floating-point `f{bits}x{n}.{add|sub|mul}` for a NEON `.f32`/`.f64`
/// vector op. NEON float SIMD is F32 (and F16, which wasm SIMD has no lanewise
/// arithmetic for - filtered out at lift).
fn simd_fadd(bits: u8) -> W<'static> {
    match bits {
        32 => W::F32x4Add,
        64 => W::F64x2Add,
        _ => unreachable!("neon fadd width {bits}"),
    }
}
fn simd_fsub(bits: u8) -> W<'static> {
    match bits {
        32 => W::F32x4Sub,
        64 => W::F64x2Sub,
        _ => unreachable!("neon fsub width {bits}"),
    }
}
fn simd_fmul(bits: u8) -> W<'static> {
    match bits {
        32 => W::F32x4Mul,
        64 => W::F64x2Mul,
        _ => unreachable!("neon fmul width {bits}"),
    }
}
fn simd_fmax(bits: u8) -> W<'static> {
    match bits {
        32 => W::F32x4Max,
        64 => W::F64x2Max,
        _ => unreachable!("neon fmax width {bits}"),
    }
}
fn simd_fmin(bits: u8) -> W<'static> {
    match bits {
        32 => W::F32x4Min,
        64 => W::F64x2Min,
        _ => unreachable!("neon fmin width {bits}"),
    }
}

/// Lanewise signed/unsigned min.
fn simd_min(bits: u8, signed: bool) -> W<'static> {
    match (bits, signed) {
        (8, true) => W::I8x16MinS,
        (8, false) => W::I8x16MinU,
        (16, true) => W::I16x8MinS,
        (16, false) => W::I16x8MinU,
        (32, true) => W::I32x4MinS,
        (32, false) => W::I32x4MinU,
        _ => unreachable!("neon min width {bits}"),
    }
}

/// Lanewise signed/unsigned max.
fn simd_max(bits: u8, signed: bool) -> W<'static> {
    match (bits, signed) {
        (8, true) => W::I8x16MaxS,
        (8, false) => W::I8x16MaxU,
        (16, true) => W::I16x8MaxS,
        (16, false) => W::I16x8MaxU,
        (32, true) => W::I32x4MaxS,
        (32, false) => W::I32x4MaxU,
        _ => unreachable!("neon max width {bits}"),
    }
}

/// Lanewise integer abs / neg.
fn simd_abs(bits: u8) -> W<'static> {
    match bits {
        8 => W::I8x16Abs,
        16 => W::I16x8Abs,
        32 => W::I32x4Abs,
        64 => W::I64x2Abs,
        _ => unreachable!("neon abs width {bits}"),
    }
}
fn simd_neg(bits: u8) -> W<'static> {
    match bits {
        8 => W::I8x16Neg,
        16 => W::I16x8Neg,
        32 => W::I32x4Neg,
        64 => W::I64x2Neg,
        _ => unreachable!("neon neg width {bits}"),
    }
}

/// Widen the low half of a `v128` from `bits`-wide elements to `2*bits` (signed or
/// unsigned zero/sign extension).
fn simd_extend_low(bits: u8, signed: bool) -> W<'static> {
    match (bits, signed) {
        (8, true) => W::I16x8ExtendLowI8x16S,
        (8, false) => W::I16x8ExtendLowI8x16U,
        (16, true) => W::I32x4ExtendLowI16x8S,
        (16, false) => W::I32x4ExtendLowI16x8U,
        (32, true) => W::I64x2ExtendLowI32x4S,
        (32, false) => W::I64x2ExtendLowI32x4U,
        _ => unreachable!("neon extend width {bits}"),
    }
}

/// Widen-and-multiply the low halves of two `v128`s (`bits` -> `2*bits`).
fn simd_extmul_low(bits: u8, signed: bool) -> W<'static> {
    match (bits, signed) {
        (8, true) => W::I16x8ExtMulLowI8x16S,
        (8, false) => W::I16x8ExtMulLowI8x16U,
        (16, true) => W::I32x4ExtMulLowI16x8S,
        (16, false) => W::I32x4ExtMulLowI16x8U,
        (32, true) => W::I64x2ExtMulLowI32x4S,
        (32, false) => W::I64x2ExtMulLowI32x4U,
        _ => unreachable!("neon extmul width {bits}"),
    }
}

/// Pairwise-add adjacent `bits`-wide elements, widening to `2*bits` (8->16 or
/// 16->32 only; wasm has no 32->64 form).
fn simd_extadd_pairwise(bits: u8, signed: bool) -> W<'static> {
    match (bits, signed) {
        (8, true) => W::I16x8ExtAddPairwiseI8x16S,
        (8, false) => W::I16x8ExtAddPairwiseI8x16U,
        (16, true) => W::I32x4ExtAddPairwiseI16x8S,
        (16, false) => W::I32x4ExtAddPairwiseI16x8U,
        _ => unreachable!("neon extadd-pairwise width {bits}"),
    }
}

/// Lanewise integer equality (`i{bits}x{n}.eq`), producing all-ones on true.
fn simd_cmp_eq(bits: u8) -> W<'static> {
    match bits {
        8 => W::I8x16Eq,
        16 => W::I16x8Eq,
        32 => W::I32x4Eq,
        64 => W::I64x2Eq,
        _ => unreachable!("neon cmpeq width {bits}"),
    }
}

/// Lanewise integer greater-than (`i{bits}x{n}.gt_s`/`gt_u`).
fn simd_cmp_gt(bits: u8, signed: bool) -> W<'static> {
    match (bits, signed) {
        (8, true) => W::I8x16GtS,
        (8, false) => W::I8x16GtU,
        (16, true) => W::I16x8GtS,
        (16, false) => W::I16x8GtU,
        (32, true) => W::I32x4GtS,
        (32, false) => W::I32x4GtU,
        (64, true) => W::I64x2GtS,
        _ => unreachable!("neon cmpgt width {bits} signed {signed}"),
    }
}

/// Lanewise integer greater-or-equal (`i{bits}x{n}.ge_s`/`ge_u`).
fn simd_cmp_ge(bits: u8, signed: bool) -> W<'static> {
    match (bits, signed) {
        (8, true) => W::I8x16GeS,
        (8, false) => W::I8x16GeU,
        (16, true) => W::I16x8GeS,
        (16, false) => W::I16x8GeU,
        (32, true) => W::I32x4GeS,
        (32, false) => W::I32x4GeU,
        (64, true) => W::I64x2GeS,
        _ => unreachable!("neon cmpge width {bits} signed {signed}"),
    }
}

/// Lanewise `i{bits}x{n}.shl` (the shift count is an `i32` operand, taken modulo the lane width).
fn simd_shl(bits: u8) -> W<'static> {
    match bits {
        8 => W::I8x16Shl,
        16 => W::I16x8Shl,
        32 => W::I32x4Shl,
        64 => W::I64x2Shl,
        _ => unreachable!("neon shl width {bits}"),
    }
}

/// Lanewise `i{bits}x{n}.shr_s`/`shr_u` (the shift count is an `i32` operand, modulo the lane width).
fn simd_shr(bits: u8, signed: bool) -> W<'static> {
    match (bits, signed) {
        (8, true) => W::I8x16ShrS,
        (8, false) => W::I8x16ShrU,
        (16, true) => W::I16x8ShrS,
        (16, false) => W::I16x8ShrU,
        (32, true) => W::I32x4ShrS,
        (32, false) => W::I32x4ShrU,
        (64, true) => W::I64x2ShrS,
        (64, false) => W::I64x2ShrU,
        _ => unreachable!("neon shr width {bits}"),
    }
}
/// `2^n` as an f32, for the fixed-point `vcvt` scale. Exact for every `n` the encoding
/// can express (a fractional bit count of 1..32, and its negation), so the scale itself
/// contributes no rounding of its own.
fn exp2f(n: i32) -> f32 {
    f32::from_bits(((127 + n) as u32) << 23)
}

/// One f32 broadcast to all four lanes of a `v128` constant.
fn f32_splat(v: f32) -> i128 {
    let b = v.to_le_bytes();
    i128::from_le_bytes([b[0], b[1], b[2], b[3]].repeat(4).try_into().expect("16 bytes"))
}


/// A v128 constant with `val`'s low `bits` bits replicated into every `bits`-wide lane, for the
/// per-lane insert masks of `vsli`/`vsri`.
fn splat_lane_mask(bits: u8, val: u64) -> i128 {
    let nbytes = (bits / 8) as usize;
    let v = val.to_le_bytes();
    let mut bytes = [0u8; 16];
    let mut off = 0;
    while off < 16 {
        bytes[off..off + nbytes].copy_from_slice(&v[0..nbytes]);
        off += nbytes;
    }
    i128::from_le_bytes(bytes)
}

/// Emit an immediate NEON shift (`vshr`/`vsra`/`vshl`/`vsli`/`vsri`). wasm SIMD takes the shift
/// count modulo the lane width, so a right shift by the full element width (a valid NEON encoding)
/// is special-cased: a logical one yields zero, an arithmetic one is clamped to `bits-1` (which
/// already produces the sign broadcast). Left shifts are always in `0..bits-1`.
fn emit_shift_imm(
    f: &mut Body,
    op: crate::ir::NeonShift,
    ty: crate::ir::NeonType,
    dst: crate::ir::NeonReg,
    src: crate::ir::NeonReg,
    amount: u8,
) {
    use crate::ir::NeonShift::*;
    let bits = ty.bits;
    let amt = amount as u32;
    // Push `src >> amt` (arithmetic iff `ty.signed`), handling the shift-out-everything case.
    let push_shifted_src = |f: &mut Body| {
        if !ty.signed && amt >= bits as u32 {
            f.instruction(&W::V128Const(0)); // logical shift by >= width clears the lane
        } else {
            neon_get(f, src);
            f.instruction(&W::I32Const(amt.min(bits as u32 - 1) as i32));
            f.instruction(&simd_shr(bits, ty.signed));
        }
    };
    // `(x + 2^(n-1)) >> n`, but computed as `(x >> n) + bit(n-1 of x)`.
    //
    // The two are equal - the rounding term depends only on the top DISCARDED bit - and
    // the second form CANNOT OVERFLOW, where the first can: at n == 1, adding 1 to a lane
    // already at its maximum wraps to the minimum and the "rounded" result comes out with
    // the wrong sign. ARM computes the sum in a wider intermediate; wasm has no wider
    // lane here, so the identity is how the width is avoided rather than papered over.
    let push_rounded_src = |f: &mut Body| {
        if amt == 0 {
            neon_get(f, src);
            return;
        }
        neon_get(f, src);
        f.instruction(&W::I32Const(amt.min(bits as u32 - 1) as i32));
        f.instruction(&simd_shr(bits, ty.signed));
        neon_get(f, src);
        f.instruction(&W::I32Const((amt - 1).min(bits as u32 - 1) as i32));
        f.instruction(&simd_shr(bits, false));
        f.instruction(&W::V128Const(splat_lane_mask(bits, 1)));
        f.instruction(&W::V128And);
        f.instruction(&simd_add(bits));
    };
    match op {
        Shr => {
            push_shifted_src(f);
            neon_set(f, dst);
        }
        Sra => {
            neon_get(f, dst);
            push_shifted_src(f);
            f.instruction(&simd_add(bits));
            neon_set(f, dst);
        }
        Rshr => {
            push_rounded_src(f);
            neon_set(f, dst);
        }
        Rsra => {
            neon_get(f, dst);
            push_rounded_src(f);
            f.instruction(&simd_add(bits));
            neon_set(f, dst);
        }
        Shl => {
            neon_get(f, src);
            f.instruction(&W::I32Const(amt as i32));
            f.instruction(&simd_shl(bits));
            neon_set(f, dst);
        }
        Sli => {
            // dst = (dst & lowmask) | (src << amt); lowmask keeps the low `amt` bits of dst.
            let lowmask = if amt == 0 { 0 } else { ((1u128 << amt) - 1) as u64 };
            neon_get(f, dst);
            f.instruction(&W::V128Const(splat_lane_mask(bits, lowmask)));
            f.instruction(&W::V128And);
            neon_get(f, src);
            f.instruction(&W::I32Const(amt as i32));
            f.instruction(&simd_shl(bits));
            f.instruction(&W::V128Or);
            neon_set(f, dst);
        }
        Sri => {
            // dst = (dst & highmask) | (src >>u amt); highmask keeps the high `amt` bits of dst.
            let highmask = if amt >= bits as u32 {
                u64::MAX
            } else {
                !(((1u128 << (bits as u32 - amt)) - 1) as u64)
            };
            neon_get(f, dst);
            f.instruction(&W::V128Const(splat_lane_mask(bits, highmask)));
            f.instruction(&W::V128And);
            if amt >= bits as u32 {
                f.instruction(&W::V128Const(0));
            } else {
                neon_get(f, src);
                f.instruction(&W::I32Const(amt as i32));
                f.instruction(&simd_shr(bits, false));
            }
            f.instruction(&W::V128Or);
            neon_set(f, dst);
        }
    }
}

fn emit_neon(f: &mut Body, op: &crate::ir::NeonStmt, base: u32, func_addr: u32) {
    use crate::ir::NeonStmt::*;
    match op {
        Bin { op: bop, ty, dst, a, b } => {
            use crate::ir::NeonBin::*;
            match bop {
                Mul if ty.bits == 8 => {
                    emit_mul_i8(f, *a, *b);
                    neon_set(f, *dst);
                }
                Add | Sub | Mul => {
                    neon_get(f, *a);
                    neon_get(f, *b);
                    f.instruction(&match (bop, ty.float) {
                        (Add, true) => simd_fadd(ty.bits),
                        (Sub, true) => simd_fsub(ty.bits),
                        (_, true) => simd_fmul(ty.bits),
                        (Add, false) => simd_add(ty.bits),
                        (Sub, false) => simd_sub(ty.bits),
                        (_, false) => simd_mul(ty.bits),
                    });
                    neon_set(f, *dst);
                }
                Max | Min => {
                    neon_get(f, *a);
                    neon_get(f, *b);
                    f.instruction(&match (matches!(bop, Max), ty.float) {
                        (true, true) => simd_fmax(ty.bits),
                        (false, true) => simd_fmin(ty.bits),
                        (true, false) => simd_max(ty.bits, ty.signed),
                        (false, false) => simd_min(ty.bits, ty.signed),
                    });
                    neon_set(f, *dst);
                }
                // >>> THE 32-BIT LANE HAS NO WASM INSTRUCTION AND IS BUILT HERE.
                //
                // wasm SIMD carries saturating add/sub for 8- and 16-bit lanes only, in
                // both signednesses. ARM has 8, 16, 32 and 64. The 32-bit forms are not
                // exotic - a football title's per-frame vector maths reaches `vqsub.u32`
                // in its first minute, and while they lifted as UNSUPPORTED the block
                // around them was a trap that took the whole frame with it.
                //
                // Unsigned needs no branch and no select:
                //   a -| b == a - min_u(a, b)      (b above a leaves zero)
                //   a +| b == min_u(a, ~b) + b     (~b is the largest a that cannot carry)
                // Signed needs the classic overflow test, and the saturation value is a
                // function of the SIGN OF `a` alone:
                //   sat  = (a >>s 31) ^ 0x7fffffff        -> INT_MIN when a < 0, else INT_MAX
                //   add overflows when both inputs differ in sign from the sum,
                //   sub overflows when the inputs differ from each other AND the result
                //   differs from `a`; either test lands in the sign bit, and an arithmetic
                //   shift by 31 spreads it to a full-lane mask for `bitselect`.
                QAdd | QSub if ty.bits == 32 => {
                    let add = matches!(bop, QAdd);
                    neon_get(f, *a);
                    f.instruction(&W::LocalSet(L_V128A));
                    neon_get(f, *b);
                    f.instruction(&W::LocalSet(L_V128B));
                    if !ty.signed {
                        if add {
                            f.instruction(&W::LocalGet(L_V128A));
                            f.instruction(&W::LocalGet(L_V128B));
                            f.instruction(&W::V128Not);
                            f.instruction(&W::I32x4MinU);
                            f.instruction(&W::LocalGet(L_V128B));
                            f.instruction(&W::I32x4Add);
                        } else {
                            f.instruction(&W::LocalGet(L_V128A));
                            f.instruction(&W::LocalGet(L_V128A));
                            f.instruction(&W::LocalGet(L_V128B));
                            f.instruction(&W::I32x4MinU);
                            f.instruction(&W::I32x4Sub);
                        }
                        neon_set(f, *dst);
                    } else {
                        // The unsaturated result, kept for both the overflow test and the
                        // value selected when there is none.
                        f.instruction(&W::LocalGet(L_V128A));
                        f.instruction(&W::LocalGet(L_V128B));
                        f.instruction(&if add { W::I32x4Add } else { W::I32x4Sub });
                        f.instruction(&W::LocalSet(L_V128C));
                        // sat = (a >>s 31) ^ 0x7fffffff
                        f.instruction(&W::LocalGet(L_V128A));
                        f.instruction(&W::I32Const(31));
                        f.instruction(&W::I32x4ShrS);
                        f.instruction(&W::V128Const(i128::from_le_bytes(
                            [0xff, 0xff, 0xff, 0x7f].repeat(4).try_into().expect("16 bytes"),
                        )));
                        f.instruction(&W::V128Xor);
                        // the unsaturated result
                        f.instruction(&W::LocalGet(L_V128C));
                        // the overflow mask, spread from the sign bit
                        if add {
                            f.instruction(&W::LocalGet(L_V128A));
                            f.instruction(&W::LocalGet(L_V128C));
                            f.instruction(&W::V128Xor);
                            f.instruction(&W::LocalGet(L_V128B));
                            f.instruction(&W::LocalGet(L_V128C));
                            f.instruction(&W::V128Xor);
                        } else {
                            f.instruction(&W::LocalGet(L_V128A));
                            f.instruction(&W::LocalGet(L_V128B));
                            f.instruction(&W::V128Xor);
                            f.instruction(&W::LocalGet(L_V128A));
                            f.instruction(&W::LocalGet(L_V128C));
                            f.instruction(&W::V128Xor);
                        }
                        f.instruction(&W::V128And);
                        f.instruction(&W::I32Const(31));
                        f.instruction(&W::I32x4ShrS);
                        f.instruction(&W::V128Bitselect);
                        neon_set(f, *dst);
                    }
                }
                QAdd | QSub => {
                    // wasm has the saturating add/sub directly for 8- and 16-bit lanes, in
                    // both signednesses; the 32-bit arm above builds what it does not have.
                    neon_get(f, *a);
                    neon_get(f, *b);
                    f.instruction(&match (matches!(bop, QAdd), ty.bits, ty.signed) {
                        (true, 8, true) => W::I8x16AddSatS,
                        (true, 8, false) => W::I8x16AddSatU,
                        (true, _, true) => W::I16x8AddSatS,
                        (true, _, false) => W::I16x8AddSatU,
                        (false, 8, true) => W::I8x16SubSatS,
                        (false, 8, false) => W::I8x16SubSatU,
                        (false, _, true) => W::I16x8SubSatS,
                        (false, _, false) => W::I16x8SubSatU,
                    });
                    neon_set(f, *dst);
                }
                HAdd | HSub | RHAdd => {
                    // `(a +- b) >> 1`, and the rounding form `(a + b + 1) >> 1`.
                    //
                    // The sum MUST NOT be formed in the element's own width: two lanes
                    // near full scale overflow it, and the halving exists precisely so
                    // that cannot happen. wasm has no widening add across a whole vector,
                    // so the identity below does it in-lane instead:
                    //
                    //   (a + b) >> 1  ==  (a >> 1) + (b >> 1) + (a & b & 1)
                    //   (a + b + 1) >> 1 == (a >> 1) + (b >> 1) + ((a | b) & 1)
                    //   (a - b) >> 1  ==  (a >> 1) - (b >> 1) - (~a & b & 1)
                    //
                    // Each term fits, so nothing overflows on the way. The shifts are
                    // arithmetic for a signed element and logical for an unsigned one,
                    // which is what carries the sign through the halving.
                    let bits = ty.bits;
                    neon_get(f, *a);
                    f.instruction(&W::LocalSet(L_V128A));
                    neon_get(f, *b);
                    f.instruction(&W::LocalSet(L_V128B));
                    let half = |f: &mut Body, local: u32| {
                        f.instruction(&W::LocalGet(local));
                        f.instruction(&W::I32Const(1));
                        f.instruction(&simd_shr(bits, ty.signed));
                    };
                    half(f, L_V128A);
                    half(f, L_V128B);
                    f.instruction(&if matches!(bop, HSub) { simd_sub(bits) } else { simd_add(bits) });
                    // The carry/borrow term, from the two low bits.
                    match bop {
                        HSub => {
                            f.instruction(&W::LocalGet(L_V128A));
                            f.instruction(&W::V128Not);
                            f.instruction(&W::LocalGet(L_V128B));
                            f.instruction(&W::V128And);
                        }
                        RHAdd => {
                            f.instruction(&W::LocalGet(L_V128A));
                            f.instruction(&W::LocalGet(L_V128B));
                            f.instruction(&W::V128Or);
                        }
                        _ => {
                            f.instruction(&W::LocalGet(L_V128A));
                            f.instruction(&W::LocalGet(L_V128B));
                            f.instruction(&W::V128And);
                        }
                    }
                    f.instruction(&W::V128Const(splat_lane_mask(bits, 1)));
                    f.instruction(&W::V128And);
                    f.instruction(&if matches!(bop, HSub) { simd_sub(bits) } else { simd_add(bits) });
                    neon_set(f, *dst);
                }
                Abd => {
                    // |a - b| = max(a, b) - min(a, b), avoiding the overflow of a
                    // straight sub-then-abs. Both operands are read twice.
                    neon_get(f, *a);
                    f.instruction(&W::LocalSet(L_V128A));
                    neon_get(f, *b);
                    f.instruction(&W::LocalSet(L_V128B));
                    f.instruction(&W::LocalGet(L_V128A));
                    f.instruction(&W::LocalGet(L_V128B));
                    f.instruction(&simd_max(ty.bits, ty.signed));
                    f.instruction(&W::LocalGet(L_V128A));
                    f.instruction(&W::LocalGet(L_V128B));
                    f.instruction(&simd_min(ty.bits, ty.signed));
                    f.instruction(&simd_sub(ty.bits));
                    neon_set(f, *dst);
                }
            }
        }
        MulAcc { ty, dst, a, b, sub } => {
            neon_get(f, *dst);
            if ty.bits == 8 {
                emit_mul_i8(f, *a, *b);
            } else {
                neon_get(f, *a);
                neon_get(f, *b);
                f.instruction(&if ty.float { simd_fmul(ty.bits) } else { simd_mul(ty.bits) });
            }
            f.instruction(&match (*sub, ty.float) {
                (true, true) => simd_fsub(ty.bits),
                (false, true) => simd_fadd(ty.bits),
                (true, false) => simd_sub(ty.bits),
                (false, false) => simd_add(ty.bits),
            });
            neon_set(f, *dst);
        }
        PairAdd { ty, dst, a, b } => {
            // No wasm horizontal add: gather the even and odd source elements of the
            // (a : b) concatenation with two shuffles, then add. `a` is source bytes
            // 0..16, `b` is 16..32.
            let ebytes = (ty.bits / 8) as usize;
            let cnt = 8 / ebytes; // elements per D register
            let mut xmask = [0u8; 16];
            let mut ymask = [0u8; 16];
            for k in 0..cnt {
                let (src_base, within) =
                    if k < cnt / 2 { (0usize, k) } else { (16usize, k - cnt / 2) };
                let even = src_base + (2 * within) * ebytes;
                let odd = src_base + (2 * within + 1) * ebytes;
                for j in 0..ebytes {
                    xmask[k * ebytes + j] = (even + j) as u8;
                    ymask[k * ebytes + j] = (odd + j) as u8;
                }
            }
            neon_get(f, *a);
            f.instruction(&W::LocalSet(L_V128A));
            neon_get(f, *b);
            f.instruction(&W::LocalSet(L_V128B));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::LocalGet(L_V128B));
            f.instruction(&W::I8x16Shuffle(xmask));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::LocalGet(L_V128B));
            f.instruction(&W::I8x16Shuffle(ymask));
            // `vpadd.f32` adds the same gathered even/odd lanes with float arithmetic.
            f.instruction(&if ty.float { simd_fadd(ty.bits) } else { simd_add(ty.bits) });
            neon_set(f, *dst);
        }
        Widen { ty, dst, a } => {
            neon_get(f, *a);
            f.instruction(&simd_extend_low(ty.bits, ty.signed));
            neon_set(f, *dst);
        }
        WideAddSub { sub, wide, ty, dst, a, b } => {
            // Wide form: `a` is already a Q of 2*bits elements; long form: widen `a`.
            neon_get(f, *a);
            if !wide {
                f.instruction(&simd_extend_low(ty.bits, ty.signed));
            }
            neon_get(f, *b);
            f.instruction(&simd_extend_low(ty.bits, ty.signed));
            f.instruction(&if *sub { simd_sub(ty.bits * 2) } else { simd_add(ty.bits * 2) });
            neon_set(f, *dst);
        }
        WideMul { acc, sub, ty, dst, a, b } => {
            if *acc {
                neon_get(f, *dst);
            }
            neon_get(f, *a);
            neon_get(f, *b);
            f.instruction(&simd_extmul_low(ty.bits, ty.signed));
            if *acc {
                f.instruction(&if *sub { simd_sub(ty.bits * 2) } else { simd_add(ty.bits * 2) });
            }
            neon_set(f, *dst);
        }
        WideMulScalar { acc, sub, ty, dst, a, src, lane } => {
            // Like `WideMul`, with the second operand a broadcast lane (the `MulScalar`
            // extract): `extmul_low` widens both low halves itself, so a splat of the raw
            // lane bits is exactly the doubleword `vmlal` reads.
            if *acc {
                neon_get(f, *dst);
            }
            neon_get(f, *a);
            neon_get(f, crate::ir::NeonReg::D(*src));
            match ty.bits {
                16 => {
                    f.instruction(&W::I16x8ExtractLaneU(*lane));
                    f.instruction(&W::I16x8Splat);
                }
                _ => {
                    f.instruction(&W::I32x4ExtractLane(*lane));
                    f.instruction(&W::I32x4Splat);
                }
            }
            f.instruction(&simd_extmul_low(ty.bits, ty.signed));
            if *acc {
                f.instruction(&if *sub { simd_sub(ty.bits * 2) } else { simd_add(ty.bits * 2) });
            }
            neon_set(f, *dst);
        }
        WideAbd { acc, ty, dst, a, b } => {
            let w = ty.bits * 2;
            neon_get(f, *a);
            f.instruction(&simd_extend_low(ty.bits, ty.signed));
            f.instruction(&W::LocalSet(L_V128A));
            neon_get(f, *b);
            f.instruction(&simd_extend_low(ty.bits, ty.signed));
            f.instruction(&W::LocalSet(L_V128B));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::LocalGet(L_V128B));
            f.instruction(&simd_max(w, ty.signed));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::LocalGet(L_V128B));
            f.instruction(&simd_min(w, ty.signed));
            f.instruction(&simd_sub(w));
            if *acc {
                f.instruction(&W::LocalSet(L_V128A));
                neon_get(f, *dst);
                f.instruction(&W::LocalGet(L_V128A));
                f.instruction(&simd_add(w));
            }
            neon_set(f, *dst);
        }
        AbdAcc { ty, dst, a, b } => {
            // dst + (max(a, b) - min(a, b)), the overflow-free difference `vabd` uses.
            neon_get(f, *a);
            f.instruction(&W::LocalSet(L_V128A));
            neon_get(f, *b);
            f.instruction(&W::LocalSet(L_V128B));
            neon_get(f, *dst);
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::LocalGet(L_V128B));
            f.instruction(&simd_max(ty.bits, ty.signed));
            f.instruction(&simd_add(ty.bits));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::LocalGet(L_V128B));
            f.instruction(&simd_min(ty.bits, ty.signed));
            f.instruction(&simd_sub(ty.bits));
            neon_set(f, *dst);
        }
        MulHigh { round, bits, dst, a, b, lane } => emit_mul_high(f, *round, *bits, *dst, *a, *b, *lane),
        HighNarrow { sub, round, esize, dst, a, b } => {
            let wide = *esize * 2;
            neon_get(f, *a);
            neon_get(f, *b);
            f.instruction(&if *sub { simd_sub(wide) } else { simd_add(wide) });
            if *round {
                f.instruction(&W::V128Const(splat_lane_mask(wide, 1u64 << (*esize - 1))));
                f.instruction(&simd_add(wide));
            }
            f.instruction(&W::LocalSet(L_V128A));
            // Gather each wide lane's high half into the low doubleword.
            let e = (*esize / 8) as usize;
            let mut mask = [0u8; 16];
            for (i, m) in mask.iter_mut().enumerate().take(8) {
                *m = (i / e * 2 * e + e + i % e) as u8;
            }
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::I8x16Shuffle(mask));
            neon_set(f, *dst);
        }
        BitwiseImm { clear, dst, val } => {
            neon_get(f, *dst);
            f.instruction(&W::V128Const(splat_lane_mask(64, *val)));
            f.instruction(&if *clear { W::V128AndNot } else { W::V128Or });
            neon_set(f, *dst);
        }
        PairLong { acc, ty, dst, a } => {
            neon_get(f, *a);
            if ty.bits == 32 {
                // No `i64x2.extadd_pairwise`: the odd element is the lane's high half and the even
                // one its low half, each extended by a shift.
                f.instruction(&W::LocalTee(L_V128A));
                f.instruction(&W::I32Const(32));
                f.instruction(&simd_shr(64, ty.signed));
                f.instruction(&W::LocalGet(L_V128A));
                f.instruction(&W::I32Const(32));
                f.instruction(&W::I64x2Shl);
                f.instruction(&W::I32Const(32));
                f.instruction(&simd_shr(64, ty.signed));
                f.instruction(&W::I64x2Add);
            } else {
                f.instruction(&simd_extadd_pairwise(ty.bits, ty.signed));
            }
            if *acc {
                f.instruction(&W::LocalSet(L_V128A));
                neon_get(f, *dst);
                f.instruction(&W::LocalGet(L_V128A));
                f.instruction(&simd_add(ty.bits * 2));
            }
            neon_set(f, *dst);
        }
        Unary { neg, ty, dst, a } => {
            neon_get(f, *a);
            f.instruction(&if ty.float {
                if *neg { W::F32x4Neg } else { W::F32x4Abs }
            } else if *neg {
                simd_neg(ty.bits)
            } else {
                simd_abs(ty.bits)
            });
            neon_set(f, *dst);
        }
        MovImm { ty, dst, imm } => {
            let mut bytes = [0u8; 16];
            match ty.bits {
                8 => bytes = [*imm as u8; 16],
                16 => {
                    let h = (*imm as u16).to_le_bytes();
                    for i in 0..8 {
                        bytes[2 * i] = h[0];
                        bytes[2 * i + 1] = h[1];
                    }
                }
                32 => {
                    let w = imm.to_le_bytes();
                    for i in 0..4 {
                        bytes[4 * i..4 * i + 4].copy_from_slice(&w);
                    }
                }
                _ => unreachable!("neon vmov.i width {}", ty.bits),
            }
            f.instruction(&W::V128Const(i128::from_le_bytes(bytes)));
            neon_set(f, *dst);
        }
        Bitwise { op, dst, a, b } => {
            use crate::ir::NeonBitwise::*;
            match op {
                And | Or | Xor => {
                    neon_get(f, *a);
                    neon_get(f, *b);
                    f.instruction(&match op {
                        And => W::V128And,
                        Or => W::V128Or,
                        _ => W::V128Xor,
                    });
                }
                // `a & ~b`.
                Bic => {
                    neon_get(f, *a);
                    neon_get(f, *b);
                    f.instruction(&W::V128AndNot);
                }
                // `a | ~b`.
                Orn => {
                    neon_get(f, *a);
                    neon_get(f, *b);
                    f.instruction(&W::V128Not);
                    f.instruction(&W::V128Or);
                }
                // The insert/select forms via `v128.bitselect(v1, v2, c) =
                // (v1 & c) | (v2 & ~c)`, each with its own operand roles - `dst`'s
                // current value is one of the inputs, read before it is rewritten.
                Bsl => {
                    // dst = (a & dst) | (b & ~dst)
                    neon_get(f, *a);
                    neon_get(f, *b);
                    neon_get(f, *dst);
                    f.instruction(&W::V128Bitselect);
                }
                Bit => {
                    // dst = (a & b) | (dst & ~b)
                    neon_get(f, *a);
                    neon_get(f, *dst);
                    neon_get(f, *b);
                    f.instruction(&W::V128Bitselect);
                }
                Bif => {
                    // dst = (dst & b) | (a & ~b)
                    neon_get(f, *dst);
                    neon_get(f, *a);
                    neon_get(f, *b);
                    f.instruction(&W::V128Bitselect);
                }
            }
            neon_set(f, *dst);
        }
        DupCore { ty, dst, rt } => {
            // Broadcast the low `ty.bits` bits of a core register to every lane.
            f.instruction(&W::GlobalGet(abi::reg_global(*rt as usize)));
            f.instruction(&match ty.bits {
                8 => W::I8x16Splat,
                16 => W::I16x8Splat,
                32 => W::I32x4Splat,
                _ => unreachable!("vdup core width {}", ty.bits),
            });
            neon_set(f, *dst);
        }
        DupLane { esize, dst, src, lane } => {
            // Broadcast one lane of source `Dsrc` to every lane. `neon_get(D)` splats
            // the 64-bit doubleword across both halves of the v128, so the wanted
            // element sits at `lane` within the low half; extract it, then splat.
            neon_get(f, crate::ir::NeonReg::D(*src));
            f.instruction(&match esize {
                8 => W::I8x16ExtractLaneU(*lane),
                16 => W::I16x8ExtractLaneU(*lane),
                32 => W::I32x4ExtractLane(*lane),
                _ => unreachable!("vdup lane width {esize}"),
            });
            f.instruction(&match esize {
                8 => W::I8x16Splat,
                16 => W::I16x8Splat,
                32 => W::I32x4Splat,
                _ => unreachable!("vdup lane width {esize}"),
            });
            neon_set(f, *dst);
        }
        MovLane { to_core, bits, signed, dreg, lane, rt } => {
            // `neon_get(D)` splats the 64-bit doubleword across the v128, so lane
            // `lane` (< lanes-per-D) sits in the low half - exactly where `ReplaceLane`
            // writes and `neon_set(D)` (which keeps the low 64 bits) reads back.
            let d = crate::ir::NeonReg::D(*dreg);
            if *to_core {
                neon_get(f, d);
                f.instruction(&match (*bits, *signed) {
                    (8, false) => W::I8x16ExtractLaneU(*lane),
                    (8, true) => W::I8x16ExtractLaneS(*lane),
                    (16, false) => W::I16x8ExtractLaneU(*lane),
                    (16, true) => W::I16x8ExtractLaneS(*lane),
                    (32, _) => W::I32x4ExtractLane(*lane),
                    _ => unreachable!("vmov lane->core width {bits}"),
                });
                f.instruction(&W::GlobalSet(abi::reg_global(*rt as usize)));
            } else {
                neon_get(f, d);
                f.instruction(&W::GlobalGet(abi::reg_global(*rt as usize)));
                f.instruction(&match bits {
                    8 => W::I8x16ReplaceLane(*lane),
                    16 => W::I16x8ReplaceLane(*lane),
                    32 => W::I32x4ReplaceLane(*lane),
                    _ => unreachable!("vmov core->lane width {bits}"),
                });
                neon_set(f, d);
            }
        }
        MovImm64 { dst, val } => {
            // `vmov.i64`: every doubleword lane gets the full 64-bit pattern.
            let lo = val.to_le_bytes();
            let mut bytes = [0u8; 16];
            bytes[0..8].copy_from_slice(&lo);
            bytes[8..16].copy_from_slice(&lo);
            f.instruction(&W::V128Const(i128::from_le_bytes(bytes)));
            neon_set(f, *dst);
        }
        ShiftImm { op, ty, dst, src, amount } => {
            emit_shift_imm(f, *op, *ty, *dst, *src, *amount);
        }
        Ext { dst, a, b, byte_off } => {
            // The destination byte width picks which shuffle: a `Q` extract is a full
            // 16-byte window into `a:b`; a `D` extract is an 8-byte window (the source
            // doublewords sit in the low half of each staged v128, so `b`'s bytes are at
            // shuffle indices 16..24). Unused upper lanes of a `D` result are dropped by
            // `neon_set`.
            let q = matches!(dst, crate::ir::NeonReg::Q(_));
            let width: u8 = if q { 16 } else { 8 };
            let mut mask = [0u8; 16];
            for i in 0..width {
                let src_byte = *byte_off + i;
                mask[i as usize] = if src_byte < width {
                    src_byte // from `a`
                } else {
                    16 + (src_byte - width) // from `b`
                };
            }
            neon_get(f, *a);
            neon_get(f, *b);
            f.instruction(&W::I8x16Shuffle(mask));
            neon_set(f, *dst);
        }
        CvtFloatInt { to_int, signed, frac, dst, src } => {
            neon_get(f, *src);
            // The fixed-point forms differ from the integer ones by ONE multiply: the
            // integer side counts in units of `2^-frac`, so scale before truncating and
            // after converting. `2^frac` is exact in f32 for every frac the encoding can
            // express (1..32), so the scale itself introduces no error.
            if *frac != 0 && *to_int {
                f.instruction(&W::V128Const(f32_splat(exp2f(*frac as i32))));
                f.instruction(&W::F32x4Mul);
            }
            f.instruction(&match (to_int, signed) {
                // Float->int rounds toward zero; wasm's saturating trunc matches NEON's
                // out-of-range clamping (NEON VCVT saturates rather than wrapping).
                (true, true) => W::I32x4TruncSatF32x4S,
                (true, false) => W::I32x4TruncSatF32x4U,
                (false, true) => W::F32x4ConvertI32x4S,
                (false, false) => W::F32x4ConvertI32x4U,
            });
            if *frac != 0 && !*to_int {
                f.instruction(&W::V128Const(f32_splat(exp2f(-(*frac as i32)))));
                f.instruction(&W::F32x4Mul);
            }
            neon_set(f, *dst);
        }
        Cmp { op, ty, dst, a, b } => {
            use crate::ir::NeonCmp::*;
            neon_get(f, *a);
            neon_get(f, *b);
            f.instruction(&match (op, ty.float) {
                (Eq, true) => W::F32x4Eq,
                (Gt, true) => W::F32x4Gt,
                (Ge, true) => W::F32x4Ge,
                (Eq, false) => simd_cmp_eq(ty.bits),
                (Gt, false) => simd_cmp_gt(ty.bits, ty.signed),
                (Ge, false) => simd_cmp_ge(ty.bits, ty.signed),
                // Le/Lt reach the IR only as compare-against-zero (`CmpZero`), never the
                // register-register `Cmp`, since the assembler folds them into Ge/Gt.
                (Le, _) | (Lt, _) => unreachable!("vcle/vclt only exist against #0"),
            });
            neon_set(f, *dst);
        }
        CmpZero { op, ty, dst, src } => {
            use crate::ir::NeonCmp::*;
            // `src <rel> 0`. Le/Lt reuse the Ge/Gt primitives with the operands swapped
            // (`src <= 0` is `0 >= src`, `src < 0` is `0 > src`), so no le/lt op is needed.
            let zero = W::V128Const(0);
            let swap = matches!(op, Le | Lt);
            if swap {
                f.instruction(&zero);
                neon_get(f, *src);
            } else {
                neon_get(f, *src);
                f.instruction(&zero);
            }
            f.instruction(&match (op, ty.float) {
                (Eq, true) => W::F32x4Eq,
                (Gt, true) | (Lt, true) => W::F32x4Gt,
                (Ge, true) | (Le, true) => W::F32x4Ge,
                (Eq, false) => simd_cmp_eq(ty.bits),
                (Gt, false) | (Lt, false) => simd_cmp_gt(ty.bits, ty.signed),
                (Ge, false) | (Le, false) => simd_cmp_ge(ty.bits, ty.signed),
            });
            neon_set(f, *dst);
        }
        CmpAbs { ge, dst, a, b } => {
            // `|a| >= |b|` / `|a| > |b|`, f32 lanes.
            neon_get(f, *a);
            f.instruction(&W::F32x4Abs);
            neon_get(f, *b);
            f.instruction(&W::F32x4Abs);
            f.instruction(&if *ge { W::F32x4Ge } else { W::F32x4Gt });
            neon_set(f, *dst);
        }
        PairMinMax { ty, min, dst, a, b } => {
            // Pairwise max/min, doubleword only: gather the even and odd elements of the
            // concatenation `a : b` (a is bytes 0..16, b is 16..32) with two shuffles, then
            // reduce. The gather is the SAME one `PairAdd` builds, and it has to be
            // element-size driven rather than fixed at 4 bytes: the integer forms of these
            // instructions exist at 8, 16 and 32 bits, and a 4-byte gather applied to a
            // `.u8` operand reduces the wrong pairs in every lane.
            let ebytes = (ty.bits / 8) as usize;
            let cnt = 8 / ebytes; // result elements (a D register's worth)
            let mut xmask = [0u8; 16];
            let mut ymask = [0u8; 16];
            for k in 0..cnt {
                let (src_base, within) =
                    if k < cnt / 2 { (0usize, k) } else { (16usize, k - cnt / 2) };
                let even = src_base + (2 * within) * ebytes;
                let odd = src_base + (2 * within + 1) * ebytes;
                for j in 0..ebytes {
                    xmask[k * ebytes + j] = (even + j) as u8;
                    ymask[k * ebytes + j] = (odd + j) as u8;
                }
            }
            neon_get(f, *a);
            f.instruction(&W::LocalSet(L_V128A));
            neon_get(f, *b);
            f.instruction(&W::LocalSet(L_V128B));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::LocalGet(L_V128B));
            f.instruction(&W::I8x16Shuffle(xmask));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::LocalGet(L_V128B));
            f.instruction(&W::I8x16Shuffle(ymask));
            f.instruction(&match (ty.float, *min) {
                (true, true) => simd_fmin(ty.bits),
                (true, false) => simd_fmax(ty.bits),
                (false, true) => simd_min(ty.bits, ty.signed),
                (false, false) => simd_max(ty.bits, ty.signed),
            });
            neon_set(f, *dst);
        }
        Rev { esize, container, dst, src } => {
            // Reverse the `esize`-bit elements within each `container`-bit group: a pure byte
            // permutation of the source with itself.
            let ebytes = (*esize / 8) as usize;
            let cbytes = (*container / 8) as usize;
            let nel = cbytes / ebytes;
            let mut mask = [0u8; 16];
            for i in 0..16usize {
                let c = i / cbytes;
                let p = i % cbytes;
                let e = p / ebytes;
                let j = p % ebytes;
                mask[i] = (c * cbytes + (nel - 1 - e) * ebytes + j) as u8;
            }
            neon_get(f, *src);
            f.instruction(&W::LocalSet(L_V128A));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::I8x16Shuffle(mask));
            neon_set(f, *dst);
        }
        ShiftReg { sat, round, ty, dst, src, amt } if *sat || *round => {
            emit_shift_reg_round_sat(f, *sat, *round, *ty, *dst, *src, *amt);
        }
        ShiftReg { ty, dst, src, amt, .. } if ty.bits == 64 => {
            emit_shift_reg_64(f, ty.signed, *dst, *src, *amt);
        }
        ShiftReg { ty, dst, src, amt, .. } => {
            // Per-lane variable shift-left by a signed amount (`vshl` register form): each lane of
            // `src` is shifted by the signed low byte of the matching `amt` lane; a negative amount
            // shifts right (arithmetic when the type is signed, else logical). wasm SIMD has no
            // vector variable shift, so extract, shift, and reinsert each lane. The saturating and
            // rounding forms are `emit_shift_reg_round_sat`'s, above.
            let w = ty.bits as i32;
            let signed = ty.signed;
            let lanes = 16 / (ty.bits as usize / 8);
            neon_get(f, *src);
            f.instruction(&W::LocalSet(L_V128A));
            neon_get(f, *amt);
            f.instruction(&W::LocalSet(L_V128B));
            neon_get(f, *src);
            f.instruction(&W::LocalSet(L_V128C)); // result accumulator, lanes overwritten below
            let extract_amt = |k: u8| -> W<'static> {
                match ty.bits {
                    8 => W::I8x16ExtractLaneU(k),
                    16 => W::I16x8ExtractLaneU(k),
                    _ => W::I32x4ExtractLane(k),
                }
            };
            let extract_src = |k: u8| -> W<'static> {
                match (ty.bits, signed) {
                    (8, true) => W::I8x16ExtractLaneS(k),
                    (8, false) => W::I8x16ExtractLaneU(k),
                    (16, true) => W::I16x8ExtractLaneS(k),
                    (16, false) => W::I16x8ExtractLaneU(k),
                    _ => W::I32x4ExtractLane(k),
                }
            };
            let replace = |k: u8| -> W<'static> {
                match ty.bits {
                    8 => W::I8x16ReplaceLane(k),
                    16 => W::I16x8ReplaceLane(k),
                    _ => W::I32x4ReplaceLane(k),
                }
            };
            for k in 0..lanes as u8 {
                // s = sign-extended low byte of amt lane k.
                f.instruction(&W::LocalGet(L_V128B));
                f.instruction(&extract_amt(k));
                f.instruction(&W::I32Const(24));
                f.instruction(&W::I32Shl);
                f.instruction(&W::I32Const(24));
                f.instruction(&W::I32ShrS);
                f.instruction(&W::LocalSet(L_T0)); // s
                // x = extended src lane k.
                f.instruction(&W::LocalGet(L_V128A));
                f.instruction(&extract_src(k));
                f.instruction(&W::LocalSet(L_T1)); // x
                // shifted = (s >= 0) ? (s >= w ? 0 : x << s)
                //                    : (r=-s >= w ? sign/0 : x >> r)
                f.instruction(&W::LocalGet(L_T0));
                f.instruction(&W::I32Const(0));
                f.instruction(&W::I32GeS);
                f.instruction(&W::If(BlockType::Result(ValType::I32)));
                {
                    f.instruction(&W::LocalGet(L_T0));
                    f.instruction(&W::I32Const(w));
                    f.instruction(&W::I32GeS);
                    f.instruction(&W::If(BlockType::Result(ValType::I32)));
                    f.instruction(&W::I32Const(0));
                    f.instruction(&W::Else);
                    f.instruction(&W::LocalGet(L_T1));
                    f.instruction(&W::LocalGet(L_T0));
                    f.instruction(&W::I32Shl);
                    f.instruction(&W::End);
                }
                f.instruction(&W::Else);
                {
                    f.instruction(&W::I32Const(0));
                    f.instruction(&W::LocalGet(L_T0));
                    f.instruction(&W::I32Sub);
                    f.instruction(&W::LocalSet(L_T2)); // r = -s
                    f.instruction(&W::LocalGet(L_T2));
                    f.instruction(&W::I32Const(w));
                    f.instruction(&W::I32GeS);
                    f.instruction(&W::If(BlockType::Result(ValType::I32)));
                    if signed {
                        // arithmetic shift by (w-1) replicates the sign bit across the lane.
                        f.instruction(&W::LocalGet(L_T1));
                        f.instruction(&W::I32Const(w - 1));
                        f.instruction(&W::I32ShrS);
                    } else {
                        f.instruction(&W::I32Const(0));
                    }
                    f.instruction(&W::Else);
                    f.instruction(&W::LocalGet(L_T1));
                    f.instruction(&W::LocalGet(L_T2));
                    f.instruction(&if signed { W::I32ShrS } else { W::I32ShrU });
                    f.instruction(&W::End);
                }
                f.instruction(&W::End);
                f.instruction(&W::LocalSet(L_T1)); // shifted result
                f.instruction(&W::LocalGet(L_V128C));
                f.instruction(&W::LocalGet(L_T1));
                f.instruction(&replace(k));
                f.instruction(&W::LocalSet(L_V128C));
            }
            f.instruction(&W::LocalGet(L_V128C));
            neon_set(f, *dst);
        }
        Test { ty, dst, a, b } => {
            // `(a AND b) != 0` per lane: AND, compare-equal-zero (all-ones where zero), then invert.
            neon_get(f, *a);
            neon_get(f, *b);
            f.instruction(&W::V128And);
            f.instruction(&W::V128Const(0));
            f.instruction(&simd_cmp_eq(ty.bits));
            f.instruction(&W::V128Not);
            neon_set(f, *dst);
        }
        NarrowShift { esize, dst, src, shift, round, sat } => {
            // Shift the 2*esize source lanes, then narrow exactly as `Narrow` /
            // `NarrowSat` do. The shift is emitted here rather than composed out of a
            // `ShiftImm` node because that node would have to write a real NEON register
            // to hand the value on, and there is no scratch NEON register to spend.
            let wide = *esize * 2;
            let src_signed = sat.is_none_or(|(s, _)| s);
            // The rounding identity, as in `emit_shift_imm`: `(x >> n) + bit(n-1 of x)`.
            neon_get(f, *src);
            f.instruction(&W::I32Const(*shift as i32));
            f.instruction(&simd_shr(wide, src_signed));
            if *round && *shift > 0 {
                neon_get(f, *src);
                f.instruction(&W::I32Const((*shift - 1) as i32));
                f.instruction(&simd_shr(wide, false));
                f.instruction(&W::V128Const(splat_lane_mask(wide, 1)));
                f.instruction(&W::V128And);
                f.instruction(&simd_add(wide));
            }
            f.instruction(&W::LocalSet(L_V128A));
            match sat {
                None => {
                    // Truncating: a pure byte gather of each lane's low `esize` bits into
                    // the low 8 bytes. The arithmetic-vs-logical question does not arise -
                    // the shift's sign-extension lands entirely above bit `esize-1`,
                    // which this gather discards.
                    let rbytes = (*esize / 8) as usize;
                    let n = 8 / rbytes;
                    let mut mask = [0u8; 16];
                    for i in 0..n {
                        for j in 0..rbytes {
                            mask[i * rbytes + j] = (i * 2 * rbytes + j) as u8;
                        }
                    }
                    f.instruction(&W::LocalGet(L_V128A));
                    f.instruction(&W::LocalGet(L_V128A));
                    f.instruction(&W::I8x16Shuffle(mask));
                }
                Some((s_signed, d_signed)) => {
                    // Saturating: wasm's `narrow` pair, which reads its input as SIGNED -
                    // so an unsigned source is clamped to the result maximum first, for
                    // the same reason as in `NarrowSat`.
                    if !*s_signed {
                        let max = ((1u32 << *esize) - 1) as i32;
                        f.instruction(&W::LocalGet(L_V128A));
                        f.instruction(&W::I32Const(max));
                        f.instruction(&if *esize == 8 { W::I16x8Splat } else { W::I32x4Splat });
                        f.instruction(&if *esize == 8 { W::I16x8MinU } else { W::I32x4MinU });
                        f.instruction(&W::LocalSet(L_V128A));
                    }
                    f.instruction(&W::LocalGet(L_V128A));
                    f.instruction(&W::LocalGet(L_V128A));
                    f.instruction(&match (*esize, *d_signed) {
                        (8, true) => W::I8x16NarrowI16x8S,
                        (8, false) => W::I8x16NarrowI16x8U,
                        (_, true) => W::I16x8NarrowI32x4S,
                        (_, false) => W::I16x8NarrowI32x4U,
                    });
                }
            }
            neon_set(f, *dst);
        }
        WidenShift { esize, dst, src, shift, signed } => {
            // Widen the low half of the source, then shift left in the WIDE lane - the
            // order matters: shifting first would throw away exactly the bits the widening
            // exists to make room for.
            neon_get(f, *src);
            f.instruction(&simd_extend_low(*esize, *signed));
            if *shift > 0 {
                f.instruction(&W::I32Const(*shift as i32));
                f.instruction(&simd_shl(*esize * 2));
            }
            neon_set(f, *dst);
        }
        Not { dst, src } => {
            neon_get(f, *src);
            f.instruction(&W::V128Not);
            neon_set(f, *dst);
        }
        PopCount { dst, src } => {
            neon_get(f, *src);
            f.instruction(&W::I8x16Popcnt);
            neon_set(f, *dst);
        }
        CountLeading { bits, sign, dst, src } => {
            // wasm SIMD has no lane count-leading, so each lane goes through `i32.clz`. The
            // lane is widened to i32 (zero-extended for vclz, sign-extended for vcls) and the
            // count taken at 32 bits, less the `32 - bits` the widening added. vcls counts the
            // bits after the sign that EQUAL it: `clz(x ^ (x >> 31)) - 1` on the sign-extended
            // value.
            let w = *bits as i32;
            let lanes = 128 / w as u8;
            neon_get(f, *src);
            f.instruction(&W::LocalSet(L_V128A));
            neon_get(f, *src);
            f.instruction(&W::LocalSet(L_V128C));
            let (extract, replace) = match (*bits, *sign) {
                (8, false) => (W::I8x16ExtractLaneU as fn(u8) -> W<'static>, W::I8x16ReplaceLane as fn(u8) -> W<'static>),
                (8, true) => (W::I8x16ExtractLaneS as fn(u8) -> W<'static>, W::I8x16ReplaceLane as fn(u8) -> W<'static>),
                (16, false) => (W::I16x8ExtractLaneU as fn(u8) -> W<'static>, W::I16x8ReplaceLane as fn(u8) -> W<'static>),
                (16, true) => (W::I16x8ExtractLaneS as fn(u8) -> W<'static>, W::I16x8ReplaceLane as fn(u8) -> W<'static>),
                _ => (W::I32x4ExtractLane as fn(u8) -> W<'static>, W::I32x4ReplaceLane as fn(u8) -> W<'static>),
            };
            for k in 0..lanes {
                f.instruction(&W::LocalGet(L_V128C));
                f.instruction(&W::LocalGet(L_V128A));
                f.instruction(&extract(k));
                if *sign {
                    f.instruction(&W::LocalTee(L_T0));
                    f.instruction(&W::LocalGet(L_T0));
                    f.instruction(&W::I32Const(31));
                    f.instruction(&W::I32ShrS);
                    f.instruction(&W::I32Xor);
                    f.instruction(&W::I32Clz);
                    f.instruction(&W::I32Const(1 + (32 - w)));
                } else {
                    f.instruction(&W::I32Clz);
                    f.instruction(&W::I32Const(32 - w));
                }
                f.instruction(&W::I32Sub);
                f.instruction(&replace(k));
                f.instruction(&W::LocalSet(L_V128C));
            }
            f.instruction(&W::LocalGet(L_V128C));
            neon_set(f, *dst);
        }
        SatAbsNeg { ty, neg, dst, src } => {
            // `vqabs`/`vqneg` differ from the plain forms at ONE input: the element's
            // minimum, whose true magnitude is one past the maximum. So compute the plain
            // result and then clamp that single case with a select - which is cheaper and
            // clearer than a widen, and exact.
            //
            // The plain results are `max(x, 0 - x)` for abs and `0 - x` for negate; the
            // wrong-at-minimum case is exactly `x == MIN`, and there the answer is MAX.
            let bits = ty.bits;
            let min = 1u64 << (bits as u32 - 1);
            let max = min - 1;
            neon_get(f, *src);
            f.instruction(&W::LocalSet(L_V128A));
            // `v128.bitselect` takes (whenSet, whenClear, mask), so MAX - the value the
            // clamped lanes want - has to be pushed FIRST, under the plain result.
            f.instruction(&W::V128Const(splat_lane_mask(bits, max)));
            // The plain (wrapping) result: `0 - x`, and for abs the larger of that and x.
            f.instruction(&W::V128Const(0));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&simd_sub(bits));
            if !*neg {
                f.instruction(&W::LocalGet(L_V128A));
                f.instruction(&simd_max(bits, true));
            }
            // The mask: set exactly in the lanes where the source was MIN.
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::V128Const(splat_lane_mask(bits, min)));
            f.instruction(&simd_cmp_eq(bits));
            f.instruction(&W::V128Bitselect);
            neon_set(f, *dst);
        }
        CvtHalfToFloat { dst, src } => {
            // IEEE f16 -> f32 on four lanes at once, the same branchless conversion the
            // scalar `CvtF32FromHalf` uses (Giesen), lifted to SIMD: scale the
            // exponent/mantissa bits by a float multiply, force the exponent for
            // inf/NaN, then splice the sign back in. Nothing here branches, so all four
            // lanes take the same path whatever they hold.
            const MAGIC: i32 = 0x7780_0000u32 as i32; // 2^112, the f16->f32 bias difference
            const INF_NAN_THRESHOLD: i32 = 0x4780_0000u32 as i32; // 65536.0
            // h = the four halves, zero-extended to i32 lanes. `extend_low` takes exactly
            // the low 64 bits, which is the `Dm` operand.
            neon_get(f, *src);
            f.instruction(&W::I32x4ExtendLowI16x8U);
            f.instruction(&W::LocalTee(L_V128A)); // h
            // o = f32(((h & 0x7fff) << 13)) * 2^112
            f.instruction(&W::I32Const(0x7fff));
            f.instruction(&W::I32x4Splat);
            f.instruction(&W::V128And);
            f.instruction(&W::I32Const(13));
            f.instruction(&W::I32x4Shl);
            f.instruction(&W::I32Const(MAGIC));
            f.instruction(&W::I32x4Splat);
            f.instruction(&W::F32x4Mul);
            f.instruction(&W::LocalTee(L_V128B)); // o.u
            // | (o.u >=u threshold ? 0x7f80_0000 : 0)
            f.instruction(&W::LocalGet(L_V128B));
            f.instruction(&W::I32Const(INF_NAN_THRESHOLD));
            f.instruction(&W::I32x4Splat);
            f.instruction(&W::I32x4GeU); // all-ones lanes where inf/NaN
            f.instruction(&W::I32Const(0x7f80_0000u32 as i32));
            f.instruction(&W::I32x4Splat);
            f.instruction(&W::V128And);
            f.instruction(&W::V128Or);
            // | (h & 0x8000) << 16
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::I32Const(0x8000));
            f.instruction(&W::I32x4Splat);
            f.instruction(&W::V128And);
            f.instruction(&W::I32Const(16));
            f.instruction(&W::I32x4Shl);
            f.instruction(&W::V128Or);
            neon_set(f, *dst);
        }
        CvtFloatToHalf { dst, src } => {
            // IEEE f32 -> f16, round-to-nearest-even, four lanes at once and branchless
            // (Giesen float_to_half_fast3_rtne, restated in SIMD). Every lane computes
            // all three candidate results - inf/NaN, subnormal, normal - and selects
            // between them with masks, because a vector cannot branch per lane.
            //
            // A retail title executes this to store animation data as half-float, so
            // "close enough" is not available: the goldens in
            // `vitaslop-conformance-suite-arm` come from qemu and pin the tie-breaking,
            // the overflow to infinity, the NaN preservation and the subnormal boundary.
            neon_get(f, *src);
            f32x4_to_f16_lanes(f);
            // Pack the four 16-bit results into the low 8 bytes - the `Dd` destination.
            f.instruction(&W::LocalTee(L_V128A));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::I8x16Shuffle([0, 1, 4, 5, 8, 9, 12, 13, 0, 0, 0, 0, 0, 0, 0, 0]));
            neon_set(f, *dst);
        }
        Narrow { esize, dst, src } => {
            // Truncate each `2*esize`-bit source element to its low `esize` bits, packing the results
            // into the low 8 bytes (the `D` result). A pure byte gather from the source.
            let rbytes = (*esize / 8) as usize;
            let n = 8 / rbytes; // result elements (fill the low 64 bits)
            let mut mask = [0u8; 16];
            for i in 0..n {
                for j in 0..rbytes {
                    mask[i * rbytes + j] = (i * 2 * rbytes + j) as u8;
                }
            }
            neon_get(f, *src);
            f.instruction(&W::LocalSet(L_V128A));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::I8x16Shuffle(mask));
            neon_set(f, *dst);
        }
        NarrowSat { esize, dst, src, src_signed, dst_signed } => {
            // wasm's `narrow` ops take TWO vectors and pack both halves, so pushing the
            // source twice puts the wanted `esize`-bit results in the low 8 bytes - which
            // is exactly the `D` destination this writes.
            //
            // They read their input as SIGNED. That is right for the two signed-source
            // forms, and WRONG for `vqmovn.uNN`, whose source above `i32::MAX` would read
            // as negative and narrow to 0 instead of to the maximum - silence where the
            // instruction means "as loud as this can go". So the unsigned-source form is
            // clamped to the result's maximum first, after which every value is small and
            // positive and the signed reading agrees.
            neon_get(f, *src);
            if !src_signed {
                let max = ((1u32 << *esize) - 1) as i32;
                f.instruction(&W::I32Const(max));
                f.instruction(&if *esize == 8 { W::I16x8Splat } else { W::I32x4Splat });
                f.instruction(&if *esize == 8 { W::I16x8MinU } else { W::I32x4MinU });
            }
            f.instruction(&W::LocalSet(L_V128A));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&match (*esize, *dst_signed) {
                (8, true) => W::I8x16NarrowI16x8S,
                (8, false) => W::I8x16NarrowI16x8U,
                (_, true) => W::I16x8NarrowI32x4S,
                (_, false) => W::I16x8NarrowI32x4U,
            });
            neon_set(f, *dst);
        }
        TableLookup { dst, table, len, index, extend } => {
            // `i8x16.swizzle(table, idx)` IS vtbl's rule for a 16-byte table: it takes the
            // byte at `idx` and yields ZERO for any index at or past the table - which is
            // exactly what vtbl does past `8 * len`. So a 1- or 2-register table is one
            // swizzle over a 16-byte vector zero-padded to length, and a 3- or 4-register
            // table is two: the second over `idx - 16`, which wraps every index below 16
            // up past the end and so contributes zero there. The two halves never both
            // hit, so OR is the join.
            neon_get(f, crate::ir::NeonReg::D(*index));
            f.instruction(&W::LocalSet(L_V128A));
            neon_table_half(f, *table, *len >= 2);
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::I8x16Swizzle);
            if *len > 2 {
                neon_table_half(f, *table + 2, *len >= 4);
                f.instruction(&W::LocalGet(L_V128A));
                f.instruction(&W::I32Const(16));
                f.instruction(&W::I8x16Splat);
                f.instruction(&W::I8x16Sub);
                f.instruction(&W::I8x16Swizzle);
                f.instruction(&W::V128Or);
            }
            if *extend {
                // vtbx leaves the destination byte alone where the index is out of range.
                // The compare is UNSIGNED because an index is a byte in 0..=255 while
                // `8 * len` is at most 32 - a signed compare would call 0x80..0xff "less"
                // and take the lookup's zero for bytes vtbx must not touch.
                f.instruction(&W::LocalSet(L_V128C));
                f.instruction(&W::LocalGet(L_V128C));
                neon_get(f, crate::ir::NeonReg::D(*dst));
                f.instruction(&W::LocalGet(L_V128A));
                f.instruction(&W::I32Const((8 * *len) as i32));
                f.instruction(&W::I8x16Splat);
                f.instruction(&W::I8x16LtU);
                f.instruction(&W::V128Bitselect);
            }
            neon_set(f, crate::ir::NeonReg::D(*dst));
        }
        MulScalar { ty, dst, a, src, lane, acc, sub } => {
            // dst = [dst -/+] a * broadcast(D[src].lane). Push the accumulator first (if any) so it
            // sits under the product for the trailing add/sub.
            if *acc {
                neon_get(f, *dst);
            }
            neon_get(f, *a);
            // Broadcast the scalar lane: `neon_get(D)` splats the doubleword, so the wanted lane
            // sits at index `lane` of the low half; extract it and splat across the vector.
            neon_get(f, crate::ir::NeonReg::D(*src));
            match ty.bits {
                16 => {
                    f.instruction(&W::I16x8ExtractLaneU(*lane));
                    f.instruction(&W::I16x8Splat);
                }
                _ => {
                    f.instruction(&W::I32x4ExtractLane(*lane));
                    f.instruction(&W::I32x4Splat);
                }
            }
            f.instruction(&if ty.float { simd_fmul(ty.bits) } else { simd_mul(ty.bits) });
            if *acc {
                f.instruction(&match (*sub, ty.float) {
                    (true, true) => simd_fsub(ty.bits),
                    (false, true) => simd_fadd(ty.bits),
                    (true, false) => simd_sub(ty.bits),
                    (false, false) => simd_add(ty.bits),
                });
            }
            neon_set(f, *dst);
        }
        ReciprocalEstimate { sqrt, dst, src } => {
            // Full-precision reciprocal: 1 / (sqrt?)(src). f32x4 only.
            f.instruction(&f32x4_splat_const(1.0));
            neon_get(f, *src);
            if *sqrt {
                f.instruction(&W::F32x4Sqrt);
            }
            f.instruction(&W::F32x4Div);
            neon_set(f, *dst);
        }
        RecipStep { sqrt, dst, a, b } => {
            // vrecps: 2 - a*b. vrsqrts: (3 - a*b) / 2 (multiply by 0.5, exact). Non-fused.
            f.instruction(&f32x4_splat_const(if *sqrt { 3.0 } else { 2.0 }));
            neon_get(f, *a);
            neon_get(f, *b);
            f.instruction(&W::F32x4Mul);
            f.instruction(&W::F32x4Sub);
            if *sqrt {
                f.instruction(&f32x4_splat_const(0.5));
                f.instruction(&W::F32x4Mul);
            }
            neon_set(f, *dst);
        }
        Permute { op, esize, a, b } => {
            // Two shuffles of the concatenation `a:b` produce the two result registers. Both results
            // depend on both inputs, so stage the inputs in scratch, stash the first result (a) in
            // `L_V128C`, write b, then write a (a plain low-bank `neon_set` clobbers `L_V128A`).
            let q = matches!(a, crate::ir::NeonReg::Q(_));
            let (mask_a, mask_b) = permute_masks(*op, *esize, q);
            neon_get(f, *a);
            f.instruction(&W::LocalSet(L_V128A));
            neon_get(f, *b);
            f.instruction(&W::LocalSet(L_V128B));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::LocalGet(L_V128B));
            f.instruction(&W::I8x16Shuffle(mask_a));
            f.instruction(&W::LocalSet(L_V128C));
            f.instruction(&W::LocalGet(L_V128A));
            f.instruction(&W::LocalGet(L_V128B));
            f.instruction(&W::I8x16Shuffle(mask_b));
            neon_set(f, *b);
            f.instruction(&W::LocalGet(L_V128C));
            neon_set(f, *a);
        }
        ElemMem { d, esize, lane, addr, load } => {
            emit_elem_mem(f, *d, *esize, *lane, addr, *load, base, func_addr)
        }
    }
}

/// A `v128` constant with `v` broadcast into all four f32 lanes.
fn f32x4_splat_const(v: f32) -> W<'static> {
    let bits = v.to_bits().to_le_bytes();
    let mut b = [0u8; 16];
    for i in 0..4 {
        b[i * 4..i * 4 + 4].copy_from_slice(&bits);
    }
    W::V128Const(i128::from_le_bytes(b))
}

/// Byte-shuffle masks for the two result registers of a two-register permute
/// ([`crate::ir::NeonStmt::Permute`]). Input `a` is shuffle bytes 0..width, `b` is 16..16+width
/// (`width` = 16 for the quad form, 8 for the double form). Elements are `esize` bits.
fn permute_masks(op: crate::ir::PermuteOp, esize: u8, q: bool) -> ([u8; 16], [u8; 16]) {
    use crate::ir::PermuteOp::*;
    let ebytes = (esize / 8) as usize;
    let width = if q { 16 } else { 8 };
    let n = width / ebytes; // elements per register
    // Per-output-element source: `(from_b, index)`.
    let mut a_el: Vec<(bool, usize)> = Vec::with_capacity(n);
    let mut b_el: Vec<(bool, usize)> = Vec::with_capacity(n);
    match op {
        Trn => {
            // Transpose adjacent pairs: a_new = [a0,b0,a2,b2,...], b_new = [a1,b1,a3,b3,...].
            for k in 0..n / 2 {
                a_el.push((false, 2 * k));
                a_el.push((true, 2 * k));
                b_el.push((false, 2 * k + 1));
                b_el.push((true, 2 * k + 1));
            }
        }
        Zip => {
            // Interleave into [a0,b0,a1,b1,...]; low n -> a_new, high n -> b_new.
            let comb = |i: usize| if i.is_multiple_of(2) { (false, i / 2) } else { (true, i / 2) };
            for j in 0..n {
                a_el.push(comb(j));
            }
            for j in 0..n {
                b_el.push(comb(n + j));
            }
        }
        Uzp => {
            // De-interleave the concatenation c = [a0..an, b0..bn]: a_new = c[even], b_new = c[odd].
            let c = |i: usize| if i < n { (false, i) } else { (true, i - n) };
            for j in 0..n {
                a_el.push(c(2 * j));
            }
            for j in 0..n {
                b_el.push(c(2 * j + 1));
            }
        }
        Swp => {
            // Each result is the other input, element for element.
            for j in 0..n {
                a_el.push((true, j));
                b_el.push((false, j));
            }
        }
    }
    let expand = |src: &[(bool, usize)]| -> [u8; 16] {
        let mut m = [0u8; 16];
        for (j, (from_b, idx)) in src.iter().enumerate() {
            let base = if *from_b { 16 } else { 0 } + idx * ebytes;
            for wb in 0..ebytes {
                m[j * ebytes + wb] = (base + wb) as u8;
            }
        }
        m
    };
    (expand(&a_el), expand(&b_el))
}

/// Emit a NEON single-element load/store ([`crate::ir::NeonStmt::ElemMem`]). A `D`
/// register is a raw 64-bit value ([`get_d_bits`]/[`set_d_bits`]); an element is
/// `esize` bits at lane offset `lane * esize`. A lane load reads `esize` bits and
/// splices them into that field of `d`; a broadcast load replicates the read
/// element across all `64/esize` lanes (a multiply by the per-lane "1" constant); a
/// lane store extracts the field and writes `esize` bits out.
#[allow(clippy::too_many_arguments)]
fn emit_elem_mem(
    f: &mut Body,
    d: u8,
    esize: u8,
    lane: crate::ir::ElemLane,
    addr: &Value,
    load: bool,
    base: u32,
    func_addr: u32,
) {
    use crate::ir::ElemLane;
    if !load {
        warn_watch_store_vector_predicate("NEON element");
    }
    let elem_mask: i64 = if esize >= 64 { -1 } else { (1i64 << esize) - 1 };
    let load_op = match esize {
        8 => W::I32Load8U(mem_arg()),
        16 => W::I32Load16U(mem_arg()),
        _ => W::I32Load(mem_arg()),
    };
    let store_op = match esize {
        8 => W::I32Store8(mem_arg()),
        16 => W::I32Store16(mem_arg()),
        _ => W::I32Store(mem_arg()),
    };
    match (lane, load) {
        (ElemLane::One(idx), true) => {
            let shift = (idx as i64) * (esize as i64);
            // cleared = d & ~(elem_mask << shift)
            get_d_bits(f, d);
            f.instruction(&W::I64Const(!(elem_mask << shift)));
            f.instruction(&W::I64And);
            // field = (zext(mem) & elem_mask) << shift
            emit_addr(f, addr, base);
            f.instruction(&load_op);
            f.instruction(&W::I64ExtendI32U);
            f.instruction(&W::I64Const(elem_mask));
            f.instruction(&W::I64And);
            f.instruction(&W::I64Const(shift));
            f.instruction(&W::I64Shl);
            // d = cleared | field
            f.instruction(&W::I64Or);
            set_d_bits(f, d);
        }
        (ElemLane::One(idx), false) => {
            // mem = (d >> shift) truncated to esize bits (the store width truncates).
            let shift = (idx as i64) * (esize as i64);
            emit_addr(f, addr, base);
            if watch_store_addr().is_some() {
                f.instruction(&W::LocalTee(L_T0));
                emit_watch_store_range(f, base, (esize as u32).div_ceil(8), func_addr);
            }
            emit_dirty_mark(f, L_DIRTY);
            get_d_bits(f, d);
            f.instruction(&W::I64Const(shift));
            f.instruction(&W::I64ShrU);
            f.instruction(&W::I32WrapI64);
            f.instruction(&store_op);
        }
        (ElemLane::All, true) => {
            // d = (zext(mem) & elem_mask) * broadcast_ones
            let broadcast_ones: i64 = match esize {
                8 => 0x0101_0101_0101_0101u64 as i64,
                16 => 0x0001_0001_0001_0001u64 as i64,
                32 => 0x0000_0001_0000_0001u64 as i64,
                _ => 1,
            };
            emit_addr(f, addr, base);
            f.instruction(&load_op);
            f.instruction(&W::I64ExtendI32U);
            f.instruction(&W::I64Const(elem_mask));
            f.instruction(&W::I64And);
            f.instruction(&W::I64Const(broadcast_ones));
            f.instruction(&W::I64Mul);
            set_d_bits(f, d);
        }
        (ElemLane::All, false) => unreachable!("store to all lanes has no encoding"),
    }
}

/// Emit N,Z,C,V for `a + b + cin`, computing only the flags in `live`. `cin` is an
/// immediate for add/sub/cmp and the C flag for adc/sbc.
///
/// # This is the largest single line in the codegen, which is why it is spelled out
/// MEASURED on a retail title: `FlagsAdd` is **39.2% of every operator the transpiler emits**,
/// over 327,641 sites - more than set-reg, store, NEON and VFP together. So each of the
/// four derivations below is worth its own case rather than one general form:
///
/// | live mask | share of sites |
/// |---|---|
/// | `NZCV` | 36.0% |
/// | none | 32.4% |
/// | `Z` | 16.2% |
/// | C live at all | 47.6% |
/// | compile-time carry-in | 99.9% |
///
/// # The result is always computed, the flags are not
/// `L_T2` (the sum) is a value in its own right, not only a flag input: an `adc`/`sbc`
/// that sets flags reads it back as [`Value::CarryAddResult`], because the C flag it
/// would otherwise re-read has already been overwritten with the carry-OUT. So the sum
/// stays unconditional and only the four flag derivations are gated, leaving a floor of
/// four operators when every flag is dead. Dropping THAT would mean proving no following
/// statement reads [`Value::CarryAddResult`] - and at 32.4% of sites the proof is worth
/// writing, which is not what an earlier reading of this comment said.
fn emit_flags_add(f: &mut Body, a: &Value, b: &Value, cin: &Value, live: FlagMask, base: u32) {
    f.flags_add_live[usize::from(live.bits() & 0b1111)] += 1;
    if matches!(cin, Value::Imm(_)) {
        f.flags_add_const_cin += 1;
    }
    // >>> A COMPILE-TIME CARRY-IN MAKES C A COMPARISON INSTEAD OF 64-BIT ARITHMETIC.
    //
    // `cin` is a runtime value only for `adc`/`sbc`/`rsc`, which read the C flag. Every
    // other flag-setting add and subtract - `adds`, `subs`, `cmp`, `cmn`, and the whole
    // reverse-subtract family - carries a literal 0 or 1, and MEASURED on this title that
    // is 99.9% of all sites. With a literal the carry-out has a closed form in 32-bit
    // arithmetic:
    //
    //   cin = 0:  res = a + b,      so carry <=> res <u  a
    //   cin = 1:  res = a + b + 1,  so carry <=> res <=u a
    //
    // (For `cin = 1`: a carry means `res = a - (2^32 - b - 1) <= a`; with no carry
    // `b + 1 >= 1` does not wrap, so `res > a`.) That is four operators against twelve,
    // and it takes the ONLY i64 arithmetic out of the integer path - which matters more
    // than the count says on a 32-bit-leaning JIT, where an i64 add is a pair.
    let cin_k = match cin {
        Value::Imm(k) => Some(*k),
        _ => None,
    };
    // `VITASLOP_FLAGS_WIDE_C=1` is the A/B ARM: it forces the i64 form everywhere, which is
    // exactly the code that was here before. Kept because this lowering is the largest
    // single line in the codegen and an operator cut is NOT a time cut on either engine
    // ([[vitaslop-operator-count-is-not-browser-time]]) - pricing it needs two arms of one
    // build, interleaved, not two builds compared across a rebuild.
    let wide = flags_wide_c();
    let cheap_c = matches!(cin_k, Some(0) | Some(1)) && !wide;
    // `a` is re-read by C (against the result) and by V; `b` only by V, and by C on the
    // i64 path that a runtime carry-in still needs.
    let keep_a = live.has(abi::Flag::C) || live.has(abi::Flag::V);
    let keep_b = live.has(abi::Flag::V) || (live.has(abi::Flag::C) && !cheap_c);
    let keep_cin = live.has(abi::Flag::C) && !cheap_c;
    // Evaluation ORDER is `a`, then `b`, then `cin` in every case: the operands can
    // contain loads, and reordering them would reorder guest reads. `local.tee` keeps a
    // copy without a second read, so the operand stays on the stack for the sum.
    emit_value(f, a, base);
    if keep_a {
        f.instruction(&W::LocalTee(L_T0));
    }
    emit_value(f, b, base);
    if keep_b {
        f.instruction(&W::LocalTee(L_T1));
    }
    f.instruction(&W::I32Add);
    match cin_k {
        // A literal zero carry-in is not an addition. It was two operators on EVERY
        // flag-setting add in the module.
        Some(0) if !wide => {}
        // A literal carry-in that the C path will not re-read. The `!keep_cin` guard is
        // load-bearing and is not dead: `cheap_c` covers only a literal 0 or 1, so a
        // literal ANYTHING ELSE still takes the i64 path, and that path reads `L_T3`.
        // Lowering only ever emits 0, 1 or the C flag today, so without the guard this
        // would be a local holding a stale value from some earlier statement - correct by
        // coincidence, and silently wrong the first time a new lowering breaks the
        // coincidence.
        Some(k) if !wide && !keep_cin => {
            f.instruction(&W::I32Const(k as i32));
            f.instruction(&W::I32Add);
        }
        _ => {
            emit_value(f, cin, base);
            if keep_cin {
                f.instruction(&W::LocalTee(L_T3)); // kept for the i64 carry below
            }
            f.instruction(&W::I32Add);
        }
    }
    f.instruction(&W::LocalSet(L_T2)); // res
    // Z = res == 0
    if live.has(abi::Flag::Z) {
        f.instruction(&W::LocalGet(L_T2));
        f.instruction(&W::I32Eqz);
        f.instruction(&W::GlobalSet(abi::flag_global(abi::Flag::Z)));
    } else {
        poison_flag(f, abi::Flag::Z);
    }
    // N = res >> 31
    if live.has(abi::Flag::N) {
        f.instruction(&W::LocalGet(L_T2));
        f.instruction(&W::I32Const(31));
        f.instruction(&W::I32ShrU);
        f.instruction(&W::GlobalSet(abi::flag_global(abi::Flag::N)));
    } else {
        poison_flag(f, abi::Flag::N);
    }
    // C. Four operators against a literal carry-in (see above); the i64 form is what a
    // RUNTIME carry-in still costs, and it is the only i64 arithmetic left in the integer
    // path.
    if live.has(abi::Flag::C) {
        match cin_k {
            Some(k) if cheap_c => {
                f.instruction(&W::LocalGet(L_T2));
                f.instruction(&W::LocalGet(L_T0));
                if k == 0 {
                    f.instruction(&W::I32LtU);
                } else {
                    f.instruction(&W::I32LeU);
                }
                f.instruction(&W::GlobalSet(abi::flag_global(abi::Flag::C)));
            }
            _ => {
                // C = (a_u64 + b_u64 + cin) >> 32.
                f.instruction(&W::LocalGet(L_T0));
                f.instruction(&W::I64ExtendI32U);
                f.instruction(&W::LocalGet(L_T1));
                f.instruction(&W::I64ExtendI32U);
                f.instruction(&W::I64Add);
                f.instruction(&W::LocalGet(L_T3));
                f.instruction(&W::I64ExtendI32U);
                f.instruction(&W::I64Add);
                f.instruction(&W::I64Const(32));
                f.instruction(&W::I64ShrU);
                f.instruction(&W::I32WrapI64);
                f.instruction(&W::GlobalSet(abi::flag_global(abi::Flag::C)));
            }
        }
    } else {
        poison_flag(f, abi::Flag::C);
    }
    // V = ((a^res) & (b^res)) >> 31.
    //
    // The same bit as the textbook `(~(a^b) & (a^res))` and one operator cheaper - it
    // needs no complement. At bit 31, writing `c` for the carry INTO that bit,
    // `res31 = a31^b31^c`, so `a31^res31 = b31^c` and `b31^res31 = a31^c`. When
    // `a31 == b31` both reduce to `a31^c`, which is the overflow; when they differ the two
    // are complements and the AND is 0, which is also the overflow. It therefore holds for
    // a carry-in of either 0 or 1, not just for the two-operand add.
    if live.has(abi::Flag::V) {
        if wide {
            // The A/B arm: the textbook `(~(a^b) & (a^res)) >> 31`.
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Xor);
            f.instruction(&W::I32Const(-1));
            f.instruction(&W::I32Xor);
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T2));
            f.instruction(&W::I32Xor);
            f.instruction(&W::I32And);
        } else {
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T2));
            f.instruction(&W::I32Xor);
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::LocalGet(L_T2));
            f.instruction(&W::I32Xor);
            f.instruction(&W::I32And);
        }
        f.instruction(&W::I32Const(31));
        f.instruction(&W::I32ShrU);
        f.instruction(&W::GlobalSet(abi::flag_global(abi::Flag::V)));
    } else {
        poison_flag(f, abi::Flag::V);
    }
}

/// Split `v` into a dynamic part and a constant addend such that
/// `v == dynamic + constant` in WRAPPING 32-bit arithmetic, which is the only arithmetic
/// either ARM or wasm `i32` does here.
///
/// Used by [`emit_addr`] to fold the rebase subtraction into an address's own
/// displacement. Every ARM addressing mode that is not a bare register carries one -
/// `[r1, #8]`, `[sp, #-4]`, a literal pool address - so this is one of the most common
/// shapes in the whole instruction stream.
fn split_const_addend(v: &Value) -> (Option<&Value>, u32) {
    match v {
        Value::Imm(k) => (None, *k),
        Value::Bin(BinOp::Add, a, b) => match (&**a, &**b) {
            (Value::Imm(k), other) | (other, Value::Imm(k)) => {
                let (dynamic, c) = split_const_addend(other);
                (dynamic, c.wrapping_add(*k))
            }
            _ => (Some(v), 0),
        },
        // `a - k` is `a + (-k)`; the negation is exact in wrapping arithmetic.
        Value::Bin(BinOp::Sub, a, b) => match &**b {
            Value::Imm(k) => {
                let (dynamic, c) = split_const_addend(a);
                (dynamic, c.wrapping_sub(*k))
            }
            _ => (Some(v), 0),
        },
        _ => (Some(v), 0),
    }
}

/// Emit a guest address as a linear-memory offset (guest addr - base).
///
/// # The rebase is free on any address with a displacement
/// The obvious form is `<address expression>; i32.const base; i32.sub`, and for
/// `[r1, #8]` that is five operators: read r1, push 8, add, push base, subtract. But
/// `(r1 + 8) - base` and `r1 + (8 - base)` are the same value - wrapping addition is
/// associative, and both ARM and wasm `i32` wrap - so the two constants fold into one and
/// it becomes three: read r1, push `8 - base`, add. An absolute address folds all the way
/// to a single constant, and a displacement that happens to equal the base folds to
/// nothing at all.
///
/// This is an identity, not an approximation: no address is out of range here that was in
/// range before, and no access moves. That matters because the alternative - putting the
/// displacement in the load's own `MemArg.offset` - is NOT an identity: wasm adds that
/// offset in 64 bits without wrapping, so a guest pointer just below `base` with a
/// positive displacement would trap where it used to read. Two operators are not worth a
/// difference in when the emulator faults.
fn emit_addr(f: &mut Body, addr: &Value, base: u32) {
    let (dynamic, constant) = split_const_addend(addr);
    let offset = constant.wrapping_sub(base);
    match dynamic {
        None => {
            f.instruction(&W::I32Const(offset as i32));
        }
        Some(v) => {
            emit_value(f, v, base);
            if offset != 0 {
                f.instruction(&W::I32Const(offset as i32));
                f.instruction(&W::I32Add);
            }
        }
    }
}

/// The `MemArg` of an atomic access. Atomics REQUIRE natural alignment in the immediate
/// (`align` = log2 of the width) and trap on a misaligned address at run time - which is also
/// what an ARM exclusive access to a misaligned address does (an alignment fault).
fn atomic_arg(align: u32) -> MemArg {
    MemArg { offset: 0, align, memory_index: 0 }
}

/// SMP `LDREX{,B,H,D}` - see [`Stmt::LoadExcl`]. Arms this instance's monitor with the GUEST
/// address and the value read, then writes the destination register(s).
fn emit_load_excl(f: &mut Body, rt: u8, rt2: Option<u8>, addr: &Value, size: MemSize, base: u32) {
    emit_addr(f, addr, base);
    f.instruction(&W::LocalTee(L_T0));
    f.instruction(&W::I32Const(base as i32));
    f.instruction(&W::I32Add);
    f.instruction(&W::GlobalSet(EXCL_ADDR_GLOBAL));
    // The monitor VERSION of this address's bucket, read BEFORE the value: a `STREX` anywhere
    // that lands between this and our own `STREX` bumps it - see `emit_store_excl`.
    emit_excl_bucket(f);
    f.instruction(&W::I32AtomicLoad(excl_ver_arg()));
    f.instruction(&W::GlobalSet(EXCL_VER_GLOBAL));
    f.instruction(&W::LocalGet(L_T0));
    match rt2 {
        None => {
            f.instruction(&match size {
                MemSize::Byte => W::I32AtomicLoad8U(atomic_arg(0)),
                MemSize::Half => W::I32AtomicLoad16U(atomic_arg(1)),
                MemSize::Word => W::I32AtomicLoad(atomic_arg(2)),
            });
            f.instruction(&W::LocalTee(L_T1));
            f.instruction(&W::GlobalSet(EXCL_VAL_GLOBAL));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::GlobalSet(abi::reg_global(rt as usize)));
        }
        Some(rt2) => {
            // One 64-bit atomic load: `LDREXD` is single-copy atomic on ARM, and two word
            // loads would let a concurrent `STREXD` tear the pair between them.
            f.instruction(&W::I64AtomicLoad(atomic_arg(3)));
            f.instruction(&W::LocalTee(L_D64));
            f.instruction(&W::GlobalSet(EXCL_VAL64_GLOBAL));
            f.instruction(&W::LocalGet(L_D64));
            f.instruction(&W::I32WrapI64);
            f.instruction(&W::GlobalSet(abi::reg_global(rt as usize)));
            f.instruction(&W::LocalGet(L_D64));
            f.instruction(&W::I64Const(32));
            f.instruction(&W::I64ShrU);
            f.instruction(&W::I32WrapI64);
            f.instruction(&W::GlobalSet(abi::reg_global(rt2 as usize)));
        }
    }
}

/// Push the byte offset, within the version table, of the bucket the armed `LDREX` address
/// (`EXCL_ADDR_GLOBAL`) hashes to: `((addr >> 2) & (COUNT - 1)) * 4`, i.e. one mask.
fn emit_excl_bucket(f: &mut Body) {
    f.instruction(&W::GlobalGet(EXCL_ADDR_GLOBAL));
    f.instruction(&W::I32Const(((abi::SMP_EXCL_VER_COUNT - 1) << 2) as i32));
    f.instruction(&W::I32And);
}

/// The atomic `MemArg` of a version word: the table's layout offset as the immediate, so the
/// host-offset shift applies to it like every other mirror access.
fn excl_ver_arg() -> MemArg {
    MemArg { offset: EXCL_VER_OFF.with(|c| c.get()), align: 2, memory_index: 0 }
}

/// SMP `STREX{,B,H,D}` - see [`Stmt::StoreExcl`]. A compare-and-swap against the value the
/// arming `LDREX` read, taken only when this instance's monitor holds THIS address; `rd` gets
/// ARM's status (0 stored, 1 refused) and the monitor is spent either way.
///
/// The page is dirty-marked BEFORE the attempt and whether or not it succeeds: a refused store
/// leaves the bytes as they were, so the extra stamp costs at most one redundant upload, while
/// a stamp taken only on success would have to be emitted inside the branch for no gain.
fn emit_store_excl(
    f: &mut Body,
    rd: u8,
    rt: u8,
    rt2: Option<u8>,
    addr: &Value,
    size: MemSize,
    base: u32,
    func_addr: u32,
) {
    emit_addr(f, addr, base);
    emit_dirty_mark(f, L_DIRTY);
    f.instruction(&W::LocalSet(L_T0));
    // The store watchpoint covers exclusive stores too - an atomic state word written only by
    // `STREX` otherwise reads as "never written" (MEASURED: a player state machine's every
    // transition is `LDREX`/`STREX`, and the watch reported one plain initialising store).
    // Logged/trapped on the ATTEMPT, refused or not; a refused one is retried at once.
    let n = match (size, rt2) {
        (_, Some(_)) => 8,
        (MemSize::Byte, None) => 1,
        (MemSize::Half, None) => 2,
        (MemSize::Word, None) => 4,
    };
    emit_watch_store_extent(f, base, WatchExtent::Const(n), func_addr);
    // >>> ARM'S MONITOR, NOT A COMPARE-AND-SWAP OF THE VALUE. On hardware ANY other store to
    // the address between `LDREX` and `STREX` fails the `STREX`; a CAS against the value read
    // succeeds whenever the value is back to what it was - the ABA hole, which a lock-free
    // POINTER list falls straight through (a head popped and pushed back between our `LDREX` and
    // `STREX` reads as unchanged, and two consumers take one node). MEASURED on a retail
    // title's job system (SceUlt queues, phone job 113): one job record completed by two
    // worker threads at boot, then a call through a reset record - the frame 0..6 GUEST FAULT
    // seen ~1 boot in 10-27, only under the parallel run.
    //
    // So every successful `STREX` also bumps a VERSION word for its address's bucket
    // ([`abi::SMP_EXCL_VER_SLOT`]), and a `STREX` takes effect only if that word is what the
    // arming `LDREX` read. The bucket is LOCKED around the value swap by moving its version
    // from even `v` to odd `v + 1`, and released at `v + 2` whether the swap won or not, so the
    // check and the swap are one step to every other `STREX`. An odd version read by `LDREX`
    // (a swap in flight elsewhere) fails at once - the guest's own loop retries, which is what
    // a `STREX` failure is for. Plain stores do not bump it; for those the value compare still
    // stands where it always did.
    f.instruction(&W::GlobalGet(EXCL_ADDR_GLOBAL));
    f.instruction(&W::LocalGet(L_T0));
    f.instruction(&W::I32Const(base as i32));
    f.instruction(&W::I32Add);
    f.instruction(&W::I32Eq);
    f.instruction(&W::GlobalGet(EXCL_VER_GLOBAL));
    f.instruction(&W::I32Const(1));
    f.instruction(&W::I32And);
    f.instruction(&W::I32Eqz);
    f.instruction(&W::I32And);
    f.instruction(&W::If(BlockType::Result(ValType::I32)));
    // Lock the bucket: CAS(version, v, v + 1) == v.
    emit_excl_bucket(f);
    f.instruction(&W::GlobalGet(EXCL_VER_GLOBAL));
    f.instruction(&W::GlobalGet(EXCL_VER_GLOBAL));
    f.instruction(&W::I32Const(1));
    f.instruction(&W::I32Add);
    f.instruction(&W::I32AtomicRmwCmpxchg(excl_ver_arg()));
    f.instruction(&W::GlobalGet(EXCL_VER_GLOBAL));
    f.instruction(&W::I32Eq);
    f.instruction(&W::If(BlockType::Result(ValType::I32)));
    f.instruction(&W::LocalGet(L_T0));
    match rt2 {
        None => {
            f.instruction(&W::GlobalGet(EXCL_VAL_GLOBAL));
            f.instruction(&W::GlobalGet(abi::reg_global(rt as usize)));
            f.instruction(&match size {
                MemSize::Byte => W::I32AtomicRmw8CmpxchgU(atomic_arg(0)),
                MemSize::Half => W::I32AtomicRmw16CmpxchgU(atomic_arg(1)),
                MemSize::Word => W::I32AtomicRmwCmpxchg(atomic_arg(2)),
            });
            // The narrow forms return the old value ZERO-EXTENDED, and the arming load was
            // zero-extending too, so the two compare as whole words.
            f.instruction(&W::GlobalGet(EXCL_VAL_GLOBAL));
            f.instruction(&W::I32Ne);
        }
        Some(rt2) => {
            f.instruction(&W::GlobalGet(EXCL_VAL64_GLOBAL));
            f.instruction(&W::GlobalGet(abi::reg_global(rt2 as usize)));
            f.instruction(&W::I64ExtendI32U);
            f.instruction(&W::I64Const(32));
            f.instruction(&W::I64Shl);
            f.instruction(&W::GlobalGet(abi::reg_global(rt as usize)));
            f.instruction(&W::I64ExtendI32U);
            f.instruction(&W::I64Or);
            f.instruction(&W::I64AtomicRmwCmpxchg(atomic_arg(3)));
            f.instruction(&W::GlobalGet(EXCL_VAL64_GLOBAL));
            f.instruction(&W::I64Ne);
        }
    }
    // Release the bucket at v + 2 (a new version, so every other armed `LDREX` on it fails),
    // keeping the swap's status.
    f.instruction(&W::LocalSet(L_T1));
    emit_excl_bucket(f);
    f.instruction(&W::GlobalGet(EXCL_VER_GLOBAL));
    f.instruction(&W::I32Const(2));
    f.instruction(&W::I32Add);
    f.instruction(&W::I32AtomicStore(excl_ver_arg()));
    f.instruction(&W::LocalGet(L_T1));
    f.instruction(&W::Else);
    f.instruction(&W::I32Const(1)); // the bucket moved since `LDREX`: refused
    f.instruction(&W::End);
    f.instruction(&W::Else);
    f.instruction(&W::I32Const(1));
    f.instruction(&W::End);
    f.instruction(&W::GlobalSet(abi::reg_global(rd as usize)));
    f.instruction(&W::I32Const(0));
    f.instruction(&W::GlobalSet(EXCL_ADDR_GLOBAL));
}

fn emit_value(f: &mut Body, v: &Value, base: u32) {
    match v {
        Value::Imm(x) => {
            f.instruction(&W::I32Const(*x as i32));
        }
        Value::Reg(r) => {
            f.instruction(&W::GlobalGet(abi::reg_global(*r as usize)));
        }
        Value::Not(a) => {
            emit_value(f, a, base);
            f.instruction(&W::I32Const(-1));
            f.instruction(&W::I32Xor);
        }
        Value::Flag(flag) => {
            // Flag globals hold 0 or 1, so a plain read is the flag's value.
            f.instruction(&W::GlobalGet(abi::flag_global(*flag)));
        }
        Value::CarryAddResult => {
            // `emit_flags_add` left `a + b + cin` in L_T2; reuse it (see the IR doc).
            f.instruction(&W::LocalGet(L_T2));
        }
        Value::ShifterOut => {
            f.instruction(&W::LocalGet(L_SHV));
        }
        Value::ShifterCarry => {
            f.instruction(&W::LocalGet(L_SHC));
        }
        Value::Clz(a) => {
            emit_value(f, a, base);
            f.instruction(&W::I32Clz);
        }
        Value::ThreadPtr => {
            f.instruction(&W::GlobalGet(abi::TP_GLOBAL));
        }
        // The monitor word, read straight out of the mirror block. A LINEAR-memory address,
        // not a guest one, so it is not rebased: the block sits outside the guest region
        // exactly so no guest pointer can reach it.
        Value::ExclAddr => {
            f.instruction(&W::I32Const(0));
            f.instruction(&W::I32Load(MemArg { offset: EXCL_OFF.with(|c| c.get()), align: 2, memory_index: 0 }));
        }
        Value::Bin(op, a, b) => {
            emit_value(f, a, base);
            emit_value(f, b, base);
            f.instruction(&binop(*op));
        }
        Value::Load { addr, size, signed } => {
            emit_addr(f, addr, base);
            if let Some(w) = watch_read_addr() {
                // Diagnostic: trap on a load from the watched guest address so the
                // reader surfaces with a backtrace (guest PC via VITASLOP_TRACK_PC).
                f.instruction(&W::LocalTee(L_T0)); // L_T0 = guest addr - base (kept)
                f.instruction(&load_op(*size, *signed));
                emit_read_watch_check(f, w, base);
            } else {
                f.instruction(&load_op(*size, *signed));
            }
        }
    }
}

/// The two closed forms [`emit_flags_add`] replaced 64-bit arithmetic and a complement
/// with, checked against the definitions they claim to equal.
///
/// # Why this is an algebra test and not an execution test
/// What changed in that lowering is an ALGEBRAIC claim - that a comparison against the
/// operand computes the same carry an i64 add's bit 32 does, and that one XOR pair
/// computes the same overflow bit the textbook complement does. The emitter mechanics
/// either side of it (which scratch local holds what, which flags are gated) are already
/// covered by the qemu-golden ARM corpus and by the three titles' bit-identical renders.
/// So the claim is stated here directly, against the FORMS THAT WERE THERE BEFORE - which
/// were themselves validated against qemu - rather than against a hand-authored golden,
/// which would only encode this author's reading of the architecture.
#[cfg(test)]
mod flags_add_identity_tests {
    /// Carry-out as the old lowering computed it: bit 32 of the 64-bit sum.
    fn carry_via_i64(a: u32, b: u32, cin: u32) -> u32 {
        (((a as u64) + (b as u64) + (cin as u64)) >> 32) as u32
    }

    /// Carry-out as the new lowering computes it, for a compile-time carry-in.
    fn carry_via_compare(a: u32, b: u32, cin: u32) -> u32 {
        let res = a.wrapping_add(b).wrapping_add(cin);
        u32::from(if cin == 0 { res < a } else { res <= a })
    }

    /// Overflow as the old lowering computed it: `(~(a^b) & (a^res)) >> 31`.
    fn overflow_via_complement(a: u32, b: u32, cin: u32) -> u32 {
        let res = a.wrapping_add(b).wrapping_add(cin);
        (!(a ^ b) & (a ^ res)) >> 31
    }

    /// Overflow as the new lowering computes it: `((a^res) & (b^res)) >> 31`.
    fn overflow_via_xor_pair(a: u32, b: u32, cin: u32) -> u32 {
        let res = a.wrapping_add(b).wrapping_add(cin);
        ((a ^ res) & (b ^ res)) >> 31
    }

    /// Values at every boundary the two forms could part company at: the sign bit, the
    /// unsigned wrap, and their immediate neighbours.
    const EDGES: [u32; 12] = [
        0,
        1,
        2,
        0x7FFF_FFFE,
        0x7FFF_FFFF,
        0x8000_0000,
        0x8000_0001,
        0xFFFF_FFFE,
        0xFFFF_FFFF,
        0x0000_FFFF,
        0xFFFF_0000,
        0x5555_5555,
    ];

    fn check(a: u32, b: u32, cin: u32) {
        assert_eq!(
            carry_via_compare(a, b, cin),
            carry_via_i64(a, b, cin),
            "carry disagrees at a={a:#x} b={b:#x} cin={cin}"
        );
        assert_eq!(
            overflow_via_xor_pair(a, b, cin),
            overflow_via_complement(a, b, cin),
            "overflow disagrees at a={a:#x} b={b:#x} cin={cin}"
        );
    }

    #[test]
    fn the_closed_forms_agree_with_the_definitions_at_every_boundary() {
        for &a in &EDGES {
            for &b in &EDGES {
                for cin in [0, 1] {
                    check(a, b, cin);
                }
            }
        }
    }

    #[test]
    fn and_over_a_wide_pseudorandom_sweep() {
        // A fixed-seed xorshift rather than a dependency: this must fail the SAME way on
        // every machine, or a disagreement found in CI cannot be reproduced here.
        let mut s: u64 = 0x243F_6A88_85A3_08D3;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for _ in 0..400_000 {
            let v = next();
            let (a, b) = (v as u32, (v >> 32) as u32);
            for cin in [0, 1] {
                check(a, b, cin);
            }
            // Half the sweep pairs a random value with an edge, which is where a
            // disagreement would actually live - two random 32-bit values almost never
            // land on a wrap.
            let e = EDGES[(v % EDGES.len() as u64) as usize];
            for cin in [0, 1] {
                check(a, e, cin);
                check(e, b, cin);
            }
        }
    }
}

#[cfg(test)]
mod addr_fold_tests {
    use super::*;

    /// Evaluate the split the way [`emit_addr`] does, given a value for the dynamic part.
    /// The whole optimisation is the claim that this equals the unfolded
    /// `(address) - base`, so the test states that claim directly.
    fn folded(addr: &Value, base: u32, dynamic_value: u32) -> u32 {
        let (dynamic, constant) = split_const_addend(addr);
        let offset = constant.wrapping_sub(base);
        match dynamic {
            None => offset,
            Some(_) => dynamic_value.wrapping_add(offset),
        }
    }

    /// Evaluate the address expression itself, then subtract the base - the form the
    /// emitter used before the fold. Only the shapes the fold recognises are needed.
    fn unfolded(addr: &Value, base: u32, dynamic_value: u32) -> u32 {
        fn eval(v: &Value, r: u32) -> u32 {
            match v {
                Value::Imm(k) => *k,
                Value::Reg(_) => r,
                Value::Bin(BinOp::Add, a, b) => eval(a, r).wrapping_add(eval(b, r)),
                Value::Bin(BinOp::Sub, a, b) => eval(a, r).wrapping_sub(eval(b, r)),
                _ => unreachable!("not a shape these tests build"),
            }
        }
        eval(addr, dynamic_value).wrapping_sub(base)
    }

    /// The fold is an IDENTITY, including at the wrap. `base` is a real Vita region base
    /// and the register values include the ones that make the arithmetic wrap round zero,
    /// which is the only place an associativity claim could fail.
    #[test]
    fn folding_the_rebase_into_the_displacement_changes_no_address() {
        let base = 0x8000_0000u32;
        let shapes = [
            Value::Reg(1),
            Value::Imm(0x8100_0000),
            Value::Bin(BinOp::Add, Box::new(Value::Reg(1)), Box::new(Value::Imm(8))),
            Value::Bin(BinOp::Add, Box::new(Value::Imm(8)), Box::new(Value::Reg(1))),
            Value::Bin(BinOp::Sub, Box::new(Value::Reg(1)), Box::new(Value::Imm(4))),
            // A displacement that cancels the base exactly, which folds to no operator.
            Value::Bin(BinOp::Add, Box::new(Value::Reg(1)), Box::new(Value::Imm(base))),
            // Nested, as a pre-indexed form with two constant steps lowers.
            Value::Bin(
                BinOp::Add,
                Box::new(Value::Bin(
                    BinOp::Add,
                    Box::new(Value::Reg(1)),
                    Box::new(Value::Imm(16)),
                )),
                Box::new(Value::Imm(0x20)),
            ),
        ];
        for r in [0u32, 1, 0x7FFF_FFFF, base, base + 0x1000, 0xFFFF_FFFF, base.wrapping_sub(1)] {
            for shape in &shapes {
                assert_eq!(
                    folded(shape, base, r),
                    unfolded(shape, base, r),
                    "shape {shape:?} at r={r:#x}"
                );
            }
        }
    }

    /// A dynamic subtrahend is NOT a constant addend and must not be folded, or
    /// `[r1, -r2]` would rebase by the wrong amount.
    #[test]
    fn a_register_operand_is_never_folded_into_the_constant() {
        let v = Value::Bin(BinOp::Sub, Box::new(Value::Reg(1)), Box::new(Value::Reg(2)));
        let (dynamic, c) = split_const_addend(&v);
        assert!(dynamic.is_some());
        assert_eq!(c, 0);
    }
}

fn binop(op: BinOp) -> W<'static> {
    match op {
        BinOp::Add => W::I32Add,
        BinOp::Sub => W::I32Sub,
        BinOp::And => W::I32And,
        BinOp::Or => W::I32Or,
        BinOp::Xor => W::I32Xor,
        BinOp::Shl => W::I32Shl,
        BinOp::Lsr => W::I32ShrU,
        BinOp::Asr => W::I32ShrS,
        BinOp::Ror => W::I32Rotr,
        BinOp::Mul => W::I32Mul,
    }
}

/// Where one operand of an emitted predicate comes from: a wasm local this form parked a
/// value in, or an ARM argument register. Exists so a list of predicate terms can name both
/// without a bare integer standing for two different things.
#[derive(Clone, Copy)]
enum Operand {
    Local(u32),
    Reg(usize),
}

fn mem_arg() -> MemArg {
    MemArg { offset: 0, align: 0, memory_index: 0 }
}

/// A one-word access at a fixed byte offset from whatever address is on the stack.
fn word_at(offset: u32) -> MemArg {
    MemArg { offset: offset as u64, align: 0, memory_index: 0 }
}

/// Which host imports may be emitted inline, and how far into linear memory an
/// inline load may reach. Built once per module from
/// [`Program::inline_imports`](crate::Program::inline_imports).
#[derive(Default)]
pub struct InlineImports {
    ops: BTreeMap<u32, crate::InlineOp>,
    /// Guest region size in bytes - the bound an inline load must stay inside.
    mem_bytes: u32,
    /// Linear-memory offset of the host-mirror block, when the layout reserved one.
    mirror_off: Option<u64>,
}

/// How a given import lowers inline, with the operand the emitter needs.
enum InlineLowering {
    /// Read through the pointer in r0, falling back to the host call unless the
    /// rebased pointer is `<= limit`.
    Guest { offset: u32, shift: u32, mask: u32, plus: u32, limit: u32 },
    /// Read through the pointer in r0 and shift the whole word LEFT, falling back to
    /// the host call when the pointer is out of range OR the loaded word exceeds `max`
    /// (the clamped case, which only the handler defines - see
    /// [`crate::InlineOp::LoadScaled`]).
    GuestScaled { offset: u32, max: u32, shl: u32, limit: u32 },
    /// Read the field word through the pointer in r0, falling back to the host call when the
    /// pointer is out of range OR the guard word matches (see
    /// [`crate::InlineOp::LoadShiftMaskUnless`]). `limit` admits BOTH words.
    GuestUnless { offset: u32, shift: u32, mask: u32, guard_offset: u32, guard_mask: u32, guard_value: u32, limit: u32 },
    /// Read the host-mirror word at this fixed linear-memory offset. No guard: the
    /// address is a constant inside the module's own reserved page, so there is no
    /// out-of-range case to fall back for.
    Mirror { off: u64 },
    /// Set r0 to a constant and return. No guard, because nothing is read and nothing is
    /// written - see [`crate::InlineOp::RetConst`].
    RetConst { value: u32 },
    /// Emit nothing at all, r0 included - see [`crate::InlineOp::Nop`].
    Nop,
    /// The real call, through the non-suspending trap - see [`crate::InlineOp::Fast`].
    Fast,
    /// Read the host-mirror word at `off` into r0, decrement the countdown word at
    /// `budget_off`, and park the thread when it reaches zero - see
    /// [`crate::InlineOp::LoadMirrorParking`].
    MirrorParking { off: u64, budget_off: u64 },
    /// The elided yield: see [`crate::InlineOp::DelayYield`].
    DelayYield { free_off: u64, run_off: u64, cap: u32 },
    /// Read the 64-bit host-mirror value at this offset into r0/r1. No guard, same
    /// reason as [`InlineLowering::Mirror`].
    MirrorPair { off: u64 },
    /// Store the 64-bit host-mirror value at this offset through the guest pointer in
    /// r0, then set r0 = 0. Guarded on the pointer, which must admit an EIGHT-byte
    /// store rather than the usual four.
    MirrorStorePair { off: u64, limit: u32 },
    /// SMP: r0 = an instance global (`InlineOp::ThreadWord`).
    SmpGlobal { global: u32 },
    /// SMP: r0:r1 = one atomic 64-bit load at `off` (`InlineOp::LoadClock64`).
    SmpClock64 { off: u64 },
    /// SMP: `*(u64 *)r0` = the same, r0 = 0 (`InlineOp::StoreClock64`).
    SmpStoreClock64 { off: u64, limit: u32 },
    /// SMP: the elided yield over the worker's runnable word and the instance counter.
    SmpDelayYield { cap: u32 },
    /// Store r1 at `r0 + offset` and set r0 = 0. Guarded on the pointer exactly like the
    /// reading forms; a rejected pointer runs the handler, which keeps defining what
    /// writing through it means.
    ArgStore { offset: u32, limit: u32 },
    /// Rewrite the `mask << shift` bitfield of the word at `r0 + offset` from r1 and set
    /// r0 = 0, leaving every other bit of that word alone. Guarded on the pointer exactly
    /// like [`InlineLowering::ArgStore`] - the word is READ as well as written, so a
    /// rejected pointer would otherwise load garbage and store it back.
    ArgStoreField { offset: u32, shift: u32, mask: u32, limit: u32 },
    /// [`InlineLowering::ArgStoreField`] behind two more guards: the guard word at
    /// `guard_offset` must not match and r1 must fit the field - see
    /// [`crate::InlineOp::StoreArgFieldChecked`]. `limit` admits BOTH words.
    ArgStoreFieldChecked { offset: u32, shift: u32, mask: u32, guard_offset: u32, guard_mask: u32, guard_value: u32, limit: u32 },
    /// Store r2 at `r0 + offset + r1 * 4` and set r0 = 0, when `r1 < count`. Guarded on
    /// BOTH the pointer and the index: an index past the end is the handler's case, and
    /// `limit` is computed against the LAST element so an in-bounds index can never reach
    /// past the end of guest memory.
    ArgStoreIndexed { offset: u32, count: u32, limit: u32 },
    /// Store the first `count` VFP single ARGUMENT registers' raw bits as a word run at
    /// `r0 + offset`. Guarded on the pointer against the run's LAST word - see
    /// [`crate::InlineOp::StoreVfpRun`].
    VfpRun { offset: u32, count: u32, limit: u32 },
    /// Store integer arguments 1..=`count` (r1..r3, then the guest stack) as a word run at
    /// `r0 + offset`. Guarded on the pointer against the run's LAST word AND - when the run
    /// reads past r3 - on `sp` against the last stack word read; `sp_limit` is `None` when
    /// the run fits in registers. See [`crate::InlineOp::StoreArgRun`].
    ArgRun { offset: u32, count: u32, limit: u32, sp_limit: Option<u32> },
    /// Copy `words` words from the pointer in r2 into the slot at `r0 + offset + r1 * stride`,
    /// stamping r2 itself ahead of them and a zero behind them. Guarded on BOTH pointers, on
    /// the index, and on r2 being non-null - see [`crate::InlineOp::CopyArgIndexed`].
    ArgCopyIndexed { offset: u32, stride: u32, count: u32, words: u32, limit: u32, src_limit: u32 },
    /// Take (`lock`) or release (`!lock`) an uncontended lightweight mutex whose state is
    /// the four words at `layout` from the pointer in r0, using the current thread id at
    /// `thread_off` in the host-mirror block. Guarded on the pointer like every other
    /// pointer form, and on its own predicate besides - see
    /// [`crate::InlineOp::LwMutexLock`].
    LwMutex { layout: crate::LwMutexLayout, thread_off: u64, limit: u32, lock: bool },
    /// The parallel-run spelling of [`InlineLowering::LwMutex`]: compare-and-swaps of the
    /// count word, the current thread from its instance global - see
    /// [`crate::InlineOp::LwMutexSmp`].
    LwMutexSmp { layout: crate::LwMutexLayout, limit: u32, lock: bool },
    /// The same take/release over a KERNEL mutex, whose state is the four words at `layout`
    /// from entry `r0 & mask` of a table at `table_off` in the host-mirror block. No pointer
    /// guard: the address is a constant inside a page this module reserved and the mask keeps
    /// every index inside the table - what makes the form EXACT is the entry's own id term,
    /// exactly as it is for the lightweight one. See [`crate::InlineOp::KernelMutexLock`].
    KMutex {
        layout: crate::LwMutexLayout,
        thread_off: u64,
        table_off: u64,
        mask: u32,
        lock: bool,
    },
    /// Bump the default-uniform ring in the context block r0 points at and hand the block
    /// back through r1 - see [`crate::InlineOp::ReserveUniformBuffer`]. Three pointers are
    /// guarded (the context, the bound program handle read out of it, and the out-parameter)
    /// and the predicate is checked besides; any of them failing runs the handler.
    ReserveUniforms { layout: crate::UniformRingLayout, limit: u32, prog_limit: u32, out_limit: u32 },
    /// Copy `r3` floats from `[sp]` into the uniform buffer in r0 and into the SA bank the
    /// mirror names - see [`crate::InlineOp::SetUniformData`]. `bank_off` is the mirror
    /// word's linear-memory address; every other bound is a constant computed here.
    SetUniformData {
        layout: crate::UniformDataLayout,
        bank_off: u64,
        param_limit: u32,
        sp_limit: u32,
        mem_bytes: u32,
    },
    /// Move or compare `r2` bytes between the pointers in r0 and (for the two-pointer
    /// kinds) r1. Guarded on both pointers AND the length, since the length is what decides
    /// how far past a pointer the access reaches - see [`emit_bulk_guard`].
    Bulk { kind: BulkKind, mem_bytes: u32 },
    /// Apply a precomputed state (r1) to the context block (r0): one `memory.copy` of the
    /// arrays block plus the uniform record and (fragment) the program handle. Three
    /// pointers, three bounds, two magics - see [`crate::InlineOp::BindPrecomputedState`].
    BindState { layout: crate::BindStateLayout, ctx_limit: u32, st_limit: u32, blk_limit: u32 },
    /// Copy a uniform-buffer table (r1) into a precomputed state's (r0) arrays block: one
    /// `memory.copy` behind the struct magic. Three bounds - the struct, the source array and
    /// the block - each against the last byte it reaches. See
    /// [`crate::InlineOp::SetAllUniformBuffers`].
    SetAllUniformBuffers {
        layout: crate::SetAllUniformBuffersLayout,
        st_limit: u32,
        src_limit: u32,
        blk_limit: u32,
    },
}

/// Which bulk operation an [`InlineLowering::Bulk`] performs. One enum rather than three
/// lowerings because the guard is identical for all three and only the body differs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BulkKind {
    /// `sceClibMemcpy`: r0 <- r1, r2 bytes, r0 preserved.
    Copy,
    /// `sceClibMemset`: r0 <- low byte of r1, r2 bytes, r0 preserved.
    Fill,
    /// `sceClibMemcmp`: r0 = the first differing byte pair's difference over r2 bytes.
    Compare,
}

impl BulkKind {
    /// Whether r1 is a POINTER (and so needs its own bound) rather than a fill byte.
    fn reads_second_pointer(self) -> bool {
        matches!(self, BulkKind::Copy | BulkKind::Compare)
    }

    /// Whether the form WRITES guest memory, and therefore owes the dirty map a stamp.
    fn writes(self) -> bool {
        matches!(self, BulkKind::Copy | BulkKind::Fill)
    }
}

impl InlineImports {
    fn new(list: &[crate::InlineImport], mem_bytes: u32, mirror_off: Option<u64>) -> Self {
        InlineImports {
            ops: list.iter().map(|i| (i.import, i.op)).collect(),
            mem_bytes,
            mirror_off,
        }
    }

    /// How import `index` lowers inline. `None` when the import has no inline form, or
    /// when guest memory is too small for the load to ever be in range (in which case
    /// the host call is not merely correct but the only option).
    fn lower(&self, index: u32) -> Option<InlineLowering> {
        match *self.ops.get(&index)? {
            crate::InlineOp::LoadShiftMask { offset, shift, mask, plus } => {
                // The load reads 4 bytes at `r0 - base + offset`, so the last rebased
                // address it may start from is `mem_bytes - 4 - offset`.
                let limit = self.mem_bytes.checked_sub(4)?.checked_sub(offset)?;
                Some(InlineLowering::Guest { offset, shift, mask, plus, limit })
            }
            crate::InlineOp::LoadScaled { offset, max, shl } => {
                let limit = self.mem_bytes.checked_sub(4)?.checked_sub(offset)?;
                Some(InlineLowering::GuestScaled { offset, max, shl, limit })
            }
            crate::InlineOp::LoadShiftMaskUnless { offset, shift, mask, guard_offset, guard_mask, guard_value } => {
                let limit = self.mem_bytes.checked_sub(4)?.checked_sub(offset.max(guard_offset))?;
                Some(InlineLowering::GuestUnless { offset, shift, mask, guard_offset, guard_mask, guard_value, limit })
            }
            crate::InlineOp::RetConst { value } => Some(InlineLowering::RetConst { value }),
            crate::InlineOp::Nop => Some(InlineLowering::Nop),
            crate::InlineOp::Fast => Some(InlineLowering::Fast),
            // The SMP forms (see each `InlineOp`). The block is unconditional, so its offset
            // is always there for the clock words and the runnable word's pointer.
            crate::InlineOp::ThreadWord { cur } => Some(InlineLowering::SmpGlobal {
                global: if cur { CUR_THREAD_GLOBAL } else { THREAD_ID_GLOBAL },
            }),
            crate::InlineOp::LoadClock64 { rtc } => {
                let base = self.mirror_off.expect("SMP clock op emitted with no mirror block");
                let slot = if rtc { abi::SMP_RTC64_SLOT } else { abi::SMP_CLOCK64_SLOT };
                Some(InlineLowering::SmpClock64 { off: base + slot as u64 * 4 })
            }
            crate::InlineOp::StoreClock64 { rtc } => {
                let base = self.mirror_off.expect("SMP clock op emitted with no mirror block");
                let slot = if rtc { abi::SMP_RTC64_SLOT } else { abi::SMP_CLOCK64_SLOT };
                let limit = self.mem_bytes.checked_sub(8)?;
                Some(InlineLowering::SmpStoreClock64 { off: base + slot as u64 * 4, limit })
            }
            crate::InlineOp::SmpDelayYield { cap } => Some(InlineLowering::SmpDelayYield { cap }),
            crate::InlineOp::LwMutexSmp { layout, lock } => {
                let limit = self.mem_bytes.checked_sub(4)?.checked_sub(layout.top())?;
                Some(InlineLowering::LwMutexSmp { layout, limit, lock })
            }
            crate::InlineOp::LoadMirror { slot } => {
                // The block is reserved by the same layout pass that fills `mirror_off`
                // from these very ops, so a mirror op without a block is a bug here, not
                // a condition to paper over with a host call.
                let base = self.mirror_off.expect("mirror op emitted with no mirror block");
                Some(InlineLowering::Mirror { off: base + slot as u64 * 4 })
            }
            crate::InlineOp::LoadMirrorParking { slot, budget } => {
                let base = self.mirror_off.expect("mirror op emitted with no mirror block");
                Some(InlineLowering::MirrorParking {
                    off: base + slot as u64 * 4,
                    budget_off: base + budget as u64 * 4,
                })
            }
            crate::InlineOp::LoadMirrorPair { slot } => {
                let base = self.mirror_off.expect("mirror op emitted with no mirror block");
                Some(InlineLowering::MirrorPair { off: base + slot as u64 * 4 })
            }
            crate::InlineOp::DelayYield { free_slot, run_slot, cap } => {
                let base = self.mirror_off.expect("mirror op emitted with no mirror block");
                Some(InlineLowering::DelayYield {
                    free_off: base + free_slot as u64 * 4,
                    run_off: base + run_slot as u64 * 4,
                    cap,
                })
            }
            crate::InlineOp::StoreMirrorPair { slot } => {
                let base = self.mirror_off.expect("mirror op emitted with no mirror block");
                // EIGHT bytes are written from the rebased pointer, so the last address
                // the store may start at is `mem_bytes - 8`, not `- 4`.
                let limit = self.mem_bytes.checked_sub(8)?;
                Some(InlineLowering::MirrorStorePair { off: base + slot as u64 * 4, limit })
            }
            crate::InlineOp::StoreArg { offset } => {
                // Four bytes at `r0 - base + offset`, same arithmetic as the reading forms.
                let limit = self.mem_bytes.checked_sub(4)?.checked_sub(offset)?;
                Some(InlineLowering::ArgStore { offset, limit })
            }
            crate::InlineOp::StoreArgField { offset, shift, mask } => {
                // One word, read and written at the same address, so the same bound as a
                // plain store.
                let limit = self.mem_bytes.checked_sub(4)?.checked_sub(offset)?;
                Some(InlineLowering::ArgStoreField { offset, shift, mask, limit })
            }
            crate::InlineOp::StoreArgFieldChecked { offset, shift, mask, guard_offset, guard_mask, guard_value } => {
                let limit = self.mem_bytes.checked_sub(4)?.checked_sub(offset.max(guard_offset))?;
                Some(InlineLowering::ArgStoreFieldChecked {
                    offset,
                    shift,
                    mask,
                    guard_offset,
                    guard_mask,
                    guard_value,
                    limit,
                })
            }
            crate::InlineOp::StoreArgFieldInPlace { offset, mask } => {
                // The SAME lowering with no shift: `(w & !mask) | (r1 & mask)` is what
                // `ArgStoreField` emits when `shift` is zero, and it already skips the `shl` in
                // that case. The two ops stay distinct one level up, where the distinction is
                // about what the HANDLER does with its argument - see
                // [`crate::InlineOp::StoreArgFieldInPlace`] - and share a single emitter, so
                // there is only one place the read-modify-write can be got wrong.
                let limit = self.mem_bytes.checked_sub(4)?.checked_sub(offset)?;
                Some(InlineLowering::ArgStoreField { offset, shift: 0, mask, limit })
            }
            crate::InlineOp::StoreArgIndexed { offset, count } => {
                // The LAST element is the one that decides the limit: an index guarded only
                // against `count` still has to land inside memory, so the pointer bound is
                // computed for `offset + (count - 1) * 4`. Bounding on element zero would
                // let a pointer near the end of memory pass the guard and store past it.
                let last = offset.checked_add(count.checked_sub(1)?.checked_mul(4)?)?;
                let limit = self.mem_bytes.checked_sub(4)?.checked_sub(last)?;
                Some(InlineLowering::ArgStoreIndexed { offset, count, limit })
            }
            crate::InlineOp::StoreVfpRun { offset, count } => {
                // The run's LAST word decides the pointer bound, same as the indexed store.
                let last = offset.checked_add(count.checked_sub(1)?.checked_mul(4)?)?;
                let limit = self.mem_bytes.checked_sub(4)?.checked_sub(last)?;
                Some(InlineLowering::VfpRun { offset, count, limit })
            }
            crate::InlineOp::StoreArgRun { offset, count } => {
                let last = offset.checked_add(count.checked_sub(1)?.checked_mul(4)?)?;
                let limit = self.mem_bytes.checked_sub(4)?.checked_sub(last)?;
                // Arguments 1..=count: the first three ride in r1..r3, the rest are read
                // from the guest stack, whose last word decides sp's own bound.
                let stack_words = count.saturating_sub(3);
                let sp_limit = if stack_words == 0 {
                    None
                } else {
                    Some(self.mem_bytes.checked_sub(4)?.checked_sub((stack_words - 1) * 4)?)
                };
                Some(InlineLowering::ArgRun { offset, count, limit, sp_limit })
            }
            crate::InlineOp::CopyArgIndexed { offset, stride, count, words } => {
                // The destination bound is computed against the LAST WORD of the LAST slot,
                // for the same reason the indexed store's is: an index inside `count` still
                // has to land inside memory, and bounding on slot zero would let a pointer
                // near the end of memory pass and write past it.
                let last_slot = offset.checked_add(count.checked_sub(1)?.checked_mul(stride)?)?;
                let last_word = last_slot.checked_add(words.checked_add(1)?.checked_mul(4)?)?;
                let limit = self.mem_bytes.checked_sub(4)?.checked_sub(last_word)?;
                // ...and the SOURCE against the last word it reads. Two pointers, two bounds:
                // a guard on one of them is not a guard.
                let src_limit = self.mem_bytes.checked_sub(words.checked_mul(4)?)?;
                Some(InlineLowering::ArgCopyIndexed { offset, stride, count, words, limit, src_limit })
            }
            crate::InlineOp::LwMutexLock { layout, thread_slot }
            | crate::InlineOp::LwMutexUnlock { layout, thread_slot } => {
                let base = self.mirror_off.expect("mirror op emitted with no mirror block");
                // The pointer must admit the LAST word of the layout, not the first: the
                // guard is one comparison for four accesses.
                let limit = self.mem_bytes.checked_sub(4)?.checked_sub(layout.top())?;
                let lock = matches!(*self.ops.get(&index)?, crate::InlineOp::LwMutexLock { .. });
                Some(InlineLowering::LwMutex {
                    layout,
                    thread_off: base + thread_slot as u64 * 4,
                    limit,
                    lock,
                })
            }
            crate::InlineOp::KernelMutexLock { layout, thread_slot, table_slot, entries }
            | crate::InlineOp::KernelMutexUnlock { layout, thread_slot, table_slot, entries } => {
                let base = self.mirror_off.expect("mirror op emitted with no mirror block");
                let lock =
                    matches!(*self.ops.get(&index)?, crate::InlineOp::KernelMutexLock { .. });
                Some(InlineLowering::KMutex {
                    layout,
                    thread_off: base + thread_slot as u64 * 4,
                    table_off: base + table_slot as u64 * 4,
                    // A power of two by construction (`vitaslop_runtime::vita::kmutex::ENTRIES`),
                    // so the index is a mask rather than a division.
                    mask: entries - 1,
                    lock,
                })
            }
            crate::InlineOp::ReserveUniformBuffer { layout } => {
                // Three pointers, three bounds, each computed against the LAST word that
                // pointer reaches: the context block (its ring and this stage's record),
                // the program handle (its memoised size and header), and the
                // out-parameter, which is one plain word.
                let limit = self.mem_bytes.checked_sub(4)?.checked_sub(layout.ctx_top())?;
                let prog_limit = self.mem_bytes.checked_sub(4)?.checked_sub(layout.prog_top())?;
                let out_limit = self.mem_bytes.checked_sub(4)?;
                Some(InlineLowering::ReserveUniforms { layout, limit, prog_limit, out_limit })
            }
            crate::InlineOp::BindPrecomputedState { layout } => {
                // Three pointers, three bounds, each against the LAST byte it reaches.
                let ctx_limit = self.mem_bytes.checked_sub(4)?.checked_sub(layout.ctx_top())?;
                let st_limit = self.mem_bytes.checked_sub(4)?.checked_sub(layout.st_top())?;
                let blk_limit = self.mem_bytes.checked_sub(layout.blk_bytes())?;
                Some(InlineLowering::BindState { layout, ctx_limit, st_limit, blk_limit })
            }
            crate::InlineOp::SetAllUniformBuffers { layout } => {
                // The struct (its two words), the source array (`bytes` from r1) and the
                // arrays block (`bytes` from `block + table_at`), each against the LAST byte
                // it reaches.
                let st_limit = self.mem_bytes.checked_sub(4)?.checked_sub(layout.st_top())?;
                let src_limit = self.mem_bytes.checked_sub(layout.bytes)?;
                let blk_limit = self.mem_bytes.checked_sub(layout.bytes)?.checked_sub(layout.table_at)?;
                Some(InlineLowering::SetAllUniformBuffers { layout, st_limit, src_limit, blk_limit })
            }
            crate::InlineOp::SetUniformData { layout } => {
                let base = self.mirror_off.expect("mirror op emitted with no mirror block");
                let param_limit = self.mem_bytes.checked_sub(4)?.checked_sub(layout.param_top())?;
                // The stack word is one plain load at `sp` itself.
                let sp_limit = self.mem_bytes.checked_sub(4)?;
                Some(InlineLowering::SetUniformData {
                    layout,
                    bank_off: base + layout.bank_slot as u64 * 4,
                    param_limit,
                    sp_limit,
                    mem_bytes: self.mem_bytes,
                })
            }
            // No constant limit to precompute: the bound depends on the LENGTH the guest
            // passes, so the whole comparison is built at runtime from `mem_bytes`.
            crate::InlineOp::MemCopy => Some(InlineLowering::Bulk {
                kind: BulkKind::Copy,
                mem_bytes: self.mem_bytes,
            }),
            crate::InlineOp::MemFill => Some(InlineLowering::Bulk {
                kind: BulkKind::Fill,
                mem_bytes: self.mem_bytes,
            }),
            crate::InlineOp::MemCompare => Some(InlineLowering::Bulk {
                kind: BulkKind::Compare,
                mem_bytes: self.mem_bytes,
            }),
        }
    }
}

/// Emit a host-import call: either the real trap, or - for an import with an inline
/// form - the memory read it amounts to.
///
/// A pointer-reading inline form is guarded so it is EXACTLY equivalent to the host
/// call, never merely equivalent in the expected case. `r0 - base` is compared
/// unsigned against the highest address the load may start from, which rejects both a
/// pointer below the image base (the subtraction wraps to a huge value - this is the
/// null-pointer case) and one too near the end of guest memory, in a single
/// comparison. Either way the real host call runs, so the handler stays the definition
/// of the behaviour and the odd cases keep their exact old semantics.
///
/// A host-mirror read takes no pointer and needs no guard: its address is a constant
/// inside a page this module reserved, so it is always in range. What makes IT exact
/// is the host-side contract in [`crate::InlineOp::LoadMirror`], not a guard here.
/// Emit the shared pointer guard for an inline form that touches guest memory through
/// r0, leaving the emitter positioned inside the IN-RANGE arm (the caller emits its body
/// and the closing `End`).
///
/// `L_T0` holds the rebased address on that arm. The single unsigned compare rejects both
/// a pointer below the image base (the subtraction wraps to a huge value, which is the
/// null-pointer case) and one too near the end of guest memory; either way the real host
/// call runs, so the handler keeps defining those cases.
/// The take-or-release a lock form performs once its ENTRY is in `L_T0` as a linear-memory
/// offset - the predicate, the two stores and the fallback call. Shared by the lightweight
/// form (whose entry is the guest's work area, bounds-guarded) and the kernel one (whose
/// entry is a table slot indexed by uid), because the state machine is the same four words
/// and one of them being wrong in only one of two copies is exactly the drift a shared
/// `LwMutexLayout` exists to prevent.
///
/// Leaves the emitter INSIDE the predicate's `if`; the caller emits the closing `End`s, since
/// only it knows whether a pointer guard is open around this.
fn emit_lock_take(
    f: &mut Body,
    layout: crate::LwMutexLayout,
    thread_off: u64,
    lock: bool,
    // A release to zero writes `NO_OWNER` (the lightweight form, whose SMP inline take reads a
    // stale owner as a recursive take); the kernel form has no parallel take and keeps the
    // owner word as its definition (`kmutex::fast_unlock`) leaves it.
    clear_owner: bool,
    base: u32,
    index: u32,
) {
    // The entry is in `L_T0`, however the caller got it there. Two values are read
    // once and used twice, so they go in locals: the current thread id from the
    // mirror, and the recursion count (tested in the predicate, then incremented or
    // decremented).
    f.instruction(&W::I32Const(0));
    f.instruction(&W::I32Load(MemArg { offset: thread_off, align: 0, memory_index: 0 }));
    f.instruction(&W::LocalSet(L_T2));
    f.instruction(&W::LocalGet(L_T0));
    f.instruction(&W::I32Load(word_at(layout.count)));
    f.instruction(&W::LocalSet(L_T1));

    // The predicate, built on the stack. Every term is a comparison, so each
    // leaves exactly 0 or 1 and the combining `and`/`or` are bitwise-safe; a raw
    // word used as a truth value here would AND its BITS with the terms either
    // side and admit takes that should have fallen back.
    //
    // r1 == 1: the lock/unlock COUNT argument. Anything else is the handler's.
    f.instruction(&W::GlobalGet(abi::reg_global(1)));
    f.instruction(&W::I32Const(1));
    f.instruction(&W::I32Eq);
    // ...and the work area names ITSELF, so this pointer is the canonical mutex
    // rather than a byte copy of one (which carries the original's id).
    f.instruction(&W::LocalGet(L_T0));
    f.instruction(&W::I32Load(word_at(layout.id)));
    f.instruction(&W::GlobalGet(abi::reg_global(0)));
    f.instruction(&W::I32Eq);
    f.instruction(&W::I32And);
    // ...and nothing is parked on it. Only the host can wake a parked thread, so
    // a mutex with waiters stays entirely on the host.
    f.instruction(&W::LocalGet(L_T0));
    f.instruction(&W::I32Load(word_at(layout.waiters)));
    f.instruction(&W::I32Eqz);
    f.instruction(&W::I32And);
    if lock {
        // ...and it is free OR already mine (a recursive take).
        f.instruction(&W::LocalGet(L_T1));
        f.instruction(&W::I32Eqz);
        f.instruction(&W::LocalGet(L_T0));
        f.instruction(&W::I32Load(word_at(layout.owner)));
        f.instruction(&W::LocalGet(L_T2));
        f.instruction(&W::I32Eq);
        f.instruction(&W::I32Or);
        f.instruction(&W::I32And);
    } else {
        // ...and it is held, AND held by me. Both, not either: releasing a mutex
        // this thread does not own is an error only the handler defines, and
        // decrementing a zero count inline would wrap it to four billion.
        f.instruction(&W::LocalGet(L_T1));
        f.instruction(&W::I32Eqz);
        f.instruction(&W::I32Eqz);
        f.instruction(&W::I32And);
        f.instruction(&W::LocalGet(L_T0));
        f.instruction(&W::I32Load(word_at(layout.owner)));
        f.instruction(&W::LocalGet(L_T2));
        f.instruction(&W::I32Eq);
        f.instruction(&W::I32And);
    }

    f.instruction(&W::If(BlockType::Empty));
    emit_watch_store_inline(f, base, L_T0, layout.count, 4, index);
    if lock {
        emit_watch_store_inline(f, base, L_T0, layout.owner, 4, index);
        // owner = cur. A no-op on the recursive arm, which is what lets one
        // branch serve both cases.
        f.instruction(&W::LocalGet(L_T0));
        f.instruction(&W::LocalGet(L_T2));
        f.instruction(&W::I32Store(word_at(layout.owner)));
    } else if clear_owner {
        // A release to zero clears the owner, as `lwwork::fast_unlock` does - see
        // `lwwork::NO_OWNER` (-1; thid 0 is a real thread, so it cannot mean "nobody").
        // The two forms are held against each other per arm, and the SMP form's inline
        // take reads a stale owner as a recursive take.
        emit_watch_store_inline(f, base, L_T0, layout.owner, 4, index);
        f.instruction(&W::LocalGet(L_T1));
        f.instruction(&W::I32Const(1));
        f.instruction(&W::I32Eq);
        f.instruction(&W::If(BlockType::Empty));
        f.instruction(&W::LocalGet(L_T0));
        f.instruction(&W::I32Const(-1));
        f.instruction(&W::I32Store(word_at(layout.owner)));
        f.instruction(&W::End);
    }
    // count += 1 (take) or -= 1 (release).
    f.instruction(&W::LocalGet(L_T0));
    f.instruction(&W::LocalGet(L_T1));
    f.instruction(&W::I32Const(1));
    f.instruction(if lock { &W::I32Add } else { &W::I32Sub });
    f.instruction(&W::I32Store(word_at(layout.count)));
    f.instruction(&W::I32Const(0));
    f.instruction(&W::GlobalSet(abi::reg_global(0)));
    f.instruction(&W::Else);
    f.instruction(&W::I32Const(index as i32));
    f.instruction(&W::Call(IMPORT_FUNC));
}

/// The body of [`crate::InlineOp::LwMutexSmp`]: the entry is in `L_T0` (rebased, aligned).
/// Leaves every `if` it opens closed; every refusal and every LOST compare-and-swap ends in
/// the host call, which settles the case under the host mutex.
fn emit_lock_take_smp(f: &mut Body, layout: crate::LwMutexLayout, lock: bool, base: u32, index: u32) {
    /// The count word's CONTENDED bit (`vitaslop_runtime::vita::lwwork::CONTENDED`).
    const BIT: i32 = i32::MIN;
    /// The owner word of a free mutex (`vitaslop_runtime::vita::lwwork::NO_OWNER`).
    const NO_OWNER: i32 = -1;
    let count = MemArg { offset: layout.count as u64, align: 2, memory_index: 0 };
    let fallback = |f: &mut Body| {
        f.instruction(&W::I32Const(index as i32));
        f.instruction(&W::Call(IMPORT_FUNC));
    };
    // t2 = the current thread (this instance's global), t1 = the count word as stored.
    f.instruction(&W::GlobalGet(CUR_THREAD_GLOBAL));
    f.instruction(&W::LocalSet(L_T2));
    f.instruction(&W::LocalGet(L_T0));
    f.instruction(&W::I32AtomicLoad(count));
    f.instruction(&W::LocalSet(L_T1));

    // The predicate; every term a comparison, so the `and`s are bitwise-safe.
    // r1 == 1 (the lock/unlock count argument)...
    f.instruction(&W::GlobalGet(abi::reg_global(1)));
    f.instruction(&W::I32Const(1));
    f.instruction(&W::I32Eq);
    // ...the work area names itself (not a byte copy, not uncreated)...
    f.instruction(&W::LocalGet(L_T0));
    f.instruction(&W::I32Load(word_at(layout.id)));
    f.instruction(&W::GlobalGet(abi::reg_global(0)));
    f.instruction(&W::I32Eq);
    f.instruction(&W::I32And);
    // ...and nobody is parked: the CONTENDED bit, in the very word the swap expects.
    f.instruction(&W::LocalGet(L_T1));
    f.instruction(&W::I32Const(BIT));
    f.instruction(&W::I32And);
    f.instruction(&W::I32Eqz);
    f.instruction(&W::I32And);
    if lock {
        // ...free, or already mine.
        f.instruction(&W::LocalGet(L_T1));
        f.instruction(&W::I32Eqz);
        f.instruction(&W::LocalGet(L_T0));
        f.instruction(&W::I32Load(word_at(layout.owner)));
        f.instruction(&W::LocalGet(L_T2));
        f.instruction(&W::I32Eq);
        f.instruction(&W::I32Or);
        f.instruction(&W::I32And);
    } else {
        // ...held, and held by me.
        f.instruction(&W::LocalGet(L_T1));
        f.instruction(&W::I32Eqz);
        f.instruction(&W::I32Eqz);
        f.instruction(&W::I32And);
        f.instruction(&W::LocalGet(L_T0));
        f.instruction(&W::I32Load(word_at(layout.owner)));
        f.instruction(&W::LocalGet(L_T2));
        f.instruction(&W::I32Eq);
        f.instruction(&W::I32And);
    }
    f.instruction(&W::If(BlockType::Empty));
    emit_watch_store_inline(f, base, L_T0, layout.count, 4, index);
    emit_watch_store_inline(f, base, L_T0, layout.owner, 4, index);
    if !lock {
        // A release to zero clears the owner FIRST - see `lwwork::NO_OWNER`.
        f.instruction(&W::LocalGet(L_T1));
        f.instruction(&W::I32Const(1));
        f.instruction(&W::I32Eq);
        f.instruction(&W::If(BlockType::Empty));
        f.instruction(&W::LocalGet(L_T0));
        f.instruction(&W::I32Const(NO_OWNER));
        f.instruction(&W::I32AtomicStore(MemArg { offset: layout.owner as u64, align: 2, memory_index: 0 }));
        f.instruction(&W::End);
    }
    // CAS(count, t1, t1 +- 1) == t1 ?
    f.instruction(&W::LocalGet(L_T0));
    f.instruction(&W::LocalGet(L_T1));
    f.instruction(&W::LocalGet(L_T1));
    f.instruction(&W::I32Const(1));
    f.instruction(if lock { &W::I32Add } else { &W::I32Sub });
    f.instruction(&W::I32AtomicRmwCmpxchg(count));
    f.instruction(&W::LocalGet(L_T1));
    f.instruction(&W::I32Eq);
    f.instruction(&W::If(BlockType::Empty));
    if lock {
        // owner = cur, AFTER the swap - a no-op on the recursive arm.
        f.instruction(&W::LocalGet(L_T0));
        f.instruction(&W::LocalGet(L_T2));
        f.instruction(&W::I32AtomicStore(MemArg { offset: layout.owner as u64, align: 2, memory_index: 0 }));
    }
    f.instruction(&W::I32Const(0));
    f.instruction(&W::GlobalSet(abi::reg_global(0)));
    f.instruction(&W::Else);
    if !lock {
        // Lost the swap (the host marked it contended): this thread still holds it, so the
        // owner goes back before the host settles the release.
        f.instruction(&W::LocalGet(L_T1));
        f.instruction(&W::I32Const(1));
        f.instruction(&W::I32Eq);
        f.instruction(&W::If(BlockType::Empty));
        f.instruction(&W::LocalGet(L_T0));
        f.instruction(&W::LocalGet(L_T2));
        f.instruction(&W::I32AtomicStore(MemArg { offset: layout.owner as u64, align: 2, memory_index: 0 }));
        f.instruction(&W::End);
    }
    fallback(f);
    f.instruction(&W::End); // the swap's `if`
    f.instruction(&W::Else);
    fallback(f);
    f.instruction(&W::End); // the predicate's `if`
}

fn emit_pointer_guard(f: &mut Body, base: u32, limit: u32, index: u32) {
    emit_pointer_guard_reg(f, 0, base, limit, index);
}

/// [`emit_pointer_guard`] over an argument register other than r0.
///
/// Every form but one takes its structure pointer FIRST, which is why the guard was written
/// around r0. `sceGxmSetUniformDataF` does not: its first argument is the buffer to write
/// and its second is the parameter record every field the form reads comes out of. A guard
/// that bounds r0 and then reads through r1 bounds the wrong pointer AND reads the wrong
/// structure - and both halves of that are silent, which is why the register is a parameter
/// now rather than a constant.
fn emit_pointer_guard_reg(f: &mut Body, reg: usize, base: u32, limit: u32, index: u32) {
    // t0 = r<reg> - base, the rebased address of the pointer argument.
    f.instruction(&W::GlobalGet(abi::reg_global(reg)));
    f.instruction(&W::I32Const(base as i32));
    f.instruction(&W::I32Sub);
    f.instruction(&W::LocalTee(L_T0));
    f.instruction(&W::I32Const(limit as i32));
    f.instruction(&W::I32GtU);
    f.instruction(&W::If(BlockType::Empty));
    f.instruction(&W::I32Const(index as i32));
    f.instruction(&W::Call(IMPORT_FUNC));
    f.instruction(&W::Else);
}

/// Emit the guard a BULK form needs, leaving the emitter inside the IN-RANGE arm with the
/// rebased destination in `L_T0`, the rebased second pointer (or the raw r1) in `L_T1`, and
/// the byte count in `L_T2`.
///
/// # Why the length is part of the bound
/// Every other pointer form reaches a distance named at emit time, so its bound is a
/// constant computed once in [`InlineImports::lower`]. Here the guest chooses the distance,
/// so the bound moves with it: the access at `p` reaches `p + len - 1`, and the only
/// admissible pointers are those with `len` bytes left in front of them. That is
/// `len <= mem_bytes` and `p - base <= mem_bytes - len`, per pointer.
///
/// The length term is not redundant with the pointer terms and cannot be dropped: without
/// it `mem_bytes - len` wraps to a huge value for an absurd length and every pointer passes.
/// The terms are combined with `or` rather than nested `if`s so the fallback is a single
/// `call`, and `or` evaluates both sides - which is why the wrapped subtraction is computed
/// even on the rejecting path and must be harmless there. It is: it is arithmetic on
/// operands, not an access.
fn emit_bulk_guard(f: &mut Body, base: u32, mem_bytes: u32, kind: BulkKind, index: u32) {
    // t2 = len, and the first rejecting term: a length larger than memory itself.
    f.instruction(&W::GlobalGet(abi::reg_global(2)));
    f.instruction(&W::LocalTee(L_T2));
    f.instruction(&W::I32Const(mem_bytes as i32));
    f.instruction(&W::I32GtU);
    // ...or the destination leaves less than `len` bytes in front of it. The single
    // unsigned compare rejects a pointer below the image base as well, by wrapping.
    f.instruction(&W::GlobalGet(abi::reg_global(0)));
    f.instruction(&W::I32Const(base as i32));
    f.instruction(&W::I32Sub);
    f.instruction(&W::LocalTee(L_T0));
    f.instruction(&W::I32Const(mem_bytes as i32));
    f.instruction(&W::LocalGet(L_T2));
    f.instruction(&W::I32Sub);
    f.instruction(&W::I32GtU);
    f.instruction(&W::I32Or);
    if kind.reads_second_pointer() {
        // ...or the source does. Two pointers, two bounds: a guard on one of them is not a
        // guard.
        f.instruction(&W::GlobalGet(abi::reg_global(1)));
        f.instruction(&W::I32Const(base as i32));
        f.instruction(&W::I32Sub);
        f.instruction(&W::LocalTee(L_T1));
        f.instruction(&W::I32Const(mem_bytes as i32));
        f.instruction(&W::LocalGet(L_T2));
        f.instruction(&W::I32Sub);
        f.instruction(&W::I32GtU);
        f.instruction(&W::I32Or);
    }
    f.instruction(&W::If(BlockType::Empty));
    f.instruction(&W::I32Const(index as i32));
    f.instruction(&W::Call(IMPORT_FUNC));
    f.instruction(&W::Else);
}

fn emit_import(f: &mut Body, index: u32, base: u32, inline: &InlineImports) {
    let (offset, shift, mask, plus, limit) = match inline.lower(index) {
        None => {
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FUNC));
            return;
        }
        Some(InlineLowering::RetConst { value }) => {
            // The whole call: one constant into r0. Nothing is loaded, so there is no
            // pointer to guard and no case that can fall back to the handler.
            f.instruction(&W::I32Const(value as i32));
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            return;
        }
        Some(InlineLowering::Nop) => {
            // A void handler that observably does nothing: the call becomes no code at all,
            // and r0 keeps the argument it was passed - which is exactly what the dispatcher
            // left there.
            return;
        }
        Some(InlineLowering::Fast) => {
            // The same call, through the trap the host binds WITHOUT suspension support.
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FAST_FUNC));
            return;
        }
        Some(InlineLowering::MirrorParking { off, budget_off }) => {
            // The READ is the same three operators as `Mirror`, and they stay TOLLED: the
            // guest really did execute this call, and the clock is charged for it exactly
            // as before.
            f.instruction(&W::I32Const(0));
            f.instruction(&W::I32Load(MemArg { offset: off, align: 0, memory_index: 0 }));
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            // The GUARD is untolled - it is the host's bookkeeping, not the guest's work,
            // and a tolled guard would move the fuel counter and with it the very schedule
            // the guard exists to correct.
            //
            //   if (--budget == 0) { park; }
            //
            // The budget word is refreshed by the same snapshot that refreshes the block,
            // once per resume, so this counts reads SINCE THIS THREAD WAS SCHEDULED. The
            // host resets it again when it parks, so a thread that is picked again without
            // a fresh snapshot cannot fall straight back through the guard.
            let mark = f.unbilled_mark();
            f.untolled(&W::I32Const(0));
            f.untolled(&W::I32Const(0));
            f.untolled(&W::I32Load(MemArg { offset: budget_off, align: 0, memory_index: 0 }));
            f.untolled(&W::I32Const(1));
            f.untolled(&W::I32Sub);
            f.untolled(&W::LocalTee(L_PARK));
            f.untolled(&W::I32Store(MemArg { offset: budget_off, align: 0, memory_index: 0 }));
            f.untolled(&W::LocalGet(L_PARK));
            f.untolled(&W::I32Eqz);
            f.untolled(&W::If(BlockType::Empty));
            f.untolled(&W::I32Const(abi::VBLANK_PARK_SELECTOR as i32));
            f.untolled(&W::Call(IMPORT_FUNC));
            f.untolled(&W::End);
            f.charge_unbilled_work(mark);
            return;
        }
        Some(InlineLowering::DelayYield { free_off, run_off, cap }) => {
            // if (r0 <= 1 && mirror[free] != 0 && mirror[run] < cap) { mirror[run]++; r0 = 0 }
            // else { call the import }. Every term is a comparison, so the `and`s are exact.
            //
            // UNTOLLED, like `MirrorParking`'s guard: this is the host's bookkeeping standing
            // in for a call, and tolling it bills the guest ~18 operators an iteration that the
            // import call it replaces did not - MEASURED to move a football title's whole intro
            // timeline ~800 frames on the desktop (`md-sane2` vs `md-sane3`).
            let mark = f.unbilled_mark();
            f.untolled(&W::GlobalGet(abi::reg_global(0)));
            f.untolled(&W::I32Const(1));
            f.untolled(&W::I32LeU);
            f.untolled(&W::I32Const(0));
            f.untolled(&W::I32Load(MemArg { offset: free_off, align: 0, memory_index: 0 }));
            f.untolled(&W::I32Const(0));
            f.untolled(&W::I32Ne);
            f.untolled(&W::I32And);
            f.untolled(&W::I32Const(0));
            f.untolled(&W::I32Load(MemArg { offset: run_off, align: 0, memory_index: 0 }));
            f.untolled(&W::I32Const(cap as i32));
            f.untolled(&W::I32LtU);
            f.untolled(&W::I32And);
            f.untolled(&W::If(BlockType::Empty));
            f.untolled(&W::I32Const(0));
            f.untolled(&W::I32Const(0));
            f.untolled(&W::I32Load(MemArg { offset: run_off, align: 0, memory_index: 0 }));
            f.untolled(&W::I32Const(1));
            f.untolled(&W::I32Add);
            f.untolled(&W::I32Store(MemArg { offset: run_off, align: 0, memory_index: 0 }));
            f.untolled(&W::I32Const(0));
            f.untolled(&W::GlobalSet(abi::reg_global(0)));
            f.untolled(&W::Else);
            f.untolled(&W::I32Const(index as i32));
            f.untolled(&W::Call(IMPORT_FUNC));
            f.untolled(&W::End);
            f.charge_unbilled_work(mark);
            return;
        }
        Some(InlineLowering::SmpGlobal { global }) => {
            f.instruction(&W::GlobalGet(global));
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            return;
        }
        Some(InlineLowering::SmpClock64 { off }) => {
            // ONE aligned atomic 64-bit load, split into the EABI pair r0 (low) : r1 (high).
            f.instruction(&W::I32Const(0));
            f.instruction(&W::I64AtomicLoad(MemArg { offset: off, align: 3, memory_index: 0 }));
            f.instruction(&W::LocalTee(L_D64));
            f.instruction(&W::I32WrapI64);
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            f.instruction(&W::LocalGet(L_D64));
            f.instruction(&W::I64Const(32));
            f.instruction(&W::I64ShrU);
            f.instruction(&W::I32WrapI64);
            f.instruction(&W::GlobalSet(abi::reg_global(1)));
            return;
        }
        Some(InlineLowering::SmpStoreClock64 { off, limit }) => {
            emit_pointer_guard(f, base, limit, index);
            emit_watch_store_inline(f, base, L_T0, 0, 8, index);
            // The guest pointer carries no alignment guarantee, so the STORE is two words -
            // it writes guest memory the guest owns, where a torn write is the guest's own
            // race. The LOAD is what must be single-copy atomic, and it is.
            f.instruction(&W::I32Const(0));
            f.instruction(&W::I64AtomicLoad(MemArg { offset: off, align: 3, memory_index: 0 }));
            f.instruction(&W::LocalSet(L_D64));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_D64));
            f.instruction(&W::I32WrapI64);
            f.instruction(&W::I32Store(mem_arg()));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_D64));
            f.instruction(&W::I64Const(32));
            f.instruction(&W::I64ShrU);
            f.instruction(&W::I32WrapI64);
            f.instruction(&W::I32Store(MemArg { offset: 4, align: 0, memory_index: 0 }));
            f.instruction(&W::I32Const(0));
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            f.instruction(&W::End);
            return;
        }
        Some(InlineLowering::SmpDelayYield { cap }) => {
            // if (r0 <= 1 && runnable[my worker] == 0 && elide < cap) { elide++; r0 = 0 }
            // else { elide = 0; call the import }. The one-worker form's two mirror words made
            // per-thread: the runnable word is found through this instance's preempt-word
            // pointer (the two sit a fixed distance apart), the counter is an instance global
            // the host zeroes at every resume. UNTOLLED for the reason `DelayYield` is.
            let mark = f.unbilled_mark();
            f.untolled(&W::GlobalGet(abi::reg_global(0)));
            f.untolled(&W::I32Const(1));
            f.untolled(&W::I32LeU);
            f.untolled(&W::GlobalGet(PREEMPT_GLOBAL));
            f.untolled(&W::I32Load(MemArg {
                offset: 4 * u64::from(abi::SMP_RUNNABLE_SLOT_OFFSET),
                align: 2,
                memory_index: 0,
            }));
            f.untolled(&W::I32Eqz);
            f.untolled(&W::I32And);
            f.untolled(&W::GlobalGet(ELIDE_GLOBAL));
            f.untolled(&W::I32Const(cap as i32));
            f.untolled(&W::I32LtU);
            f.untolled(&W::I32And);
            f.untolled(&W::If(BlockType::Empty));
            f.untolled(&W::GlobalGet(ELIDE_GLOBAL));
            f.untolled(&W::I32Const(1));
            f.untolled(&W::I32Add);
            f.untolled(&W::GlobalSet(ELIDE_GLOBAL));
            f.untolled(&W::I32Const(0));
            f.untolled(&W::GlobalSet(abi::reg_global(0)));
            f.untolled(&W::Else);
            f.untolled(&W::I32Const(0));
            f.untolled(&W::GlobalSet(ELIDE_GLOBAL));
            f.untolled(&W::I32Const(index as i32));
            f.untolled(&W::Call(IMPORT_FUNC));
            f.untolled(&W::End);
            f.charge_unbilled_work(mark);
            return;
        }
        Some(InlineLowering::Mirror { off }) => {
            // r0 = the mirror word. Address zero plus a constant `offset`, so the whole
            // read is one `i32.load` against a literal.
            f.instruction(&W::I32Const(0));
            f.instruction(&W::I32Load(MemArg { offset: off, align: 0, memory_index: 0 }));
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            return;
        }
        Some(InlineLowering::MirrorPair { off }) => {
            // r0 = low word, r1 = high word: the ARM EABI's 64-bit return pair.
            f.instruction(&W::I32Const(0));
            f.instruction(&W::I32Load(MemArg { offset: off, align: 0, memory_index: 0 }));
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            f.instruction(&W::I32Const(0));
            f.instruction(&W::I32Load(MemArg { offset: off + 4, align: 0, memory_index: 0 }));
            f.instruction(&W::GlobalSet(abi::reg_global(1)));
            return;
        }
        Some(InlineLowering::MirrorStorePair { off, limit }) => {
            emit_pointer_guard(f, base, limit, index);
            // *(u64 *)r0 = the mirror pair. Written as two i32 stores rather than one
            // i64 store because the guest pointer carries no alignment guarantee, and
            // the two halves are two separate mirror words in any case.
            emit_watch_store_inline(f, base, L_T0, 0, 8, index);
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Const(0));
            f.instruction(&W::I32Load(MemArg { offset: off, align: 0, memory_index: 0 }));
            f.instruction(&W::I32Store(mem_arg()));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Const(0));
            f.instruction(&W::I32Load(MemArg { offset: off + 4, align: 0, memory_index: 0 }));
            f.instruction(&W::I32Store(MemArg { offset: 4, align: 0, memory_index: 0 }));
            // The handler returns 0 on success, and the guarded path is the success path.
            f.instruction(&W::I32Const(0));
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            f.instruction(&W::End);
            return;
        }
        Some(InlineLowering::ArgStore { offset, limit }) => {
            emit_pointer_guard(f, base, limit, index);
            // *(u32 *)(r0 + offset) = r1
            emit_watch_store_inline(f, base, L_T0, offset, 4, index);
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::GlobalGet(abi::reg_global(1)));
            f.instruction(&W::I32Store(MemArg { offset: offset as u64, align: 0, memory_index: 0 }));
            // The handler returns 0, and the guarded path is the one it would have taken.
            f.instruction(&W::I32Const(0));
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            f.instruction(&W::End);
            return;
        }
        Some(InlineLowering::ArgStoreField { offset, shift, mask, limit }) => {
            emit_pointer_guard(f, base, limit, index);
            emit_field_store(f, base, offset, shift, mask, index);
            f.instruction(&W::End);
            return;
        }
        Some(InlineLowering::ArgStoreFieldChecked {
            offset,
            shift,
            mask,
            guard_offset,
            guard_mask,
            guard_value,
            limit,
        }) => {
            emit_pointer_guard(f, base, limit, index);
            // In range. A matching guard word OR a value wider than the field is a refusal
            // the handler defines (see `InlineOp::StoreArgFieldChecked`).
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Load(MemArg { offset: guard_offset as u64, align: 0, memory_index: 0 }));
            f.instruction(&W::I32Const(guard_mask as i32));
            f.instruction(&W::I32And);
            f.instruction(&W::I32Const(guard_value as i32));
            f.instruction(&W::I32Eq);
            f.instruction(&W::GlobalGet(abi::reg_global(1)));
            f.instruction(&W::I32Const(mask as i32));
            f.instruction(&W::I32GtU);
            f.instruction(&W::I32Or);
            f.instruction(&W::If(BlockType::Empty));
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FUNC));
            f.instruction(&W::Else);
            emit_field_store(f, base, offset, shift, mask, index);
            f.instruction(&W::End); // the refusal test
            f.instruction(&W::End); // the pointer guard's `if`
            return;
        }
        Some(InlineLowering::ArgStoreIndexed { offset, count, limit }) => {
            emit_pointer_guard(f, base, limit, index);
            // In range. Hand an out-of-bounds INDEX back to the handler - it is the one
            // that defines that case (it reports it), and storing past the array here
            // would overwrite a neighbouring field with nothing to say so.
            f.instruction(&W::GlobalGet(abi::reg_global(1)));
            f.instruction(&W::I32Const(count as i32));
            f.instruction(&W::I32GeU);
            f.instruction(&W::If(BlockType::Empty));
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FUNC));
            f.instruction(&W::Else);
            // *(u32 *)(r0 + offset + r1 * 4) = r2. The element address is parked in `L_T1`
            // rather than left on the stack, because the watchpoint has to test it and a
            // stack temporary cannot be read twice.
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::GlobalGet(abi::reg_global(1)));
            f.instruction(&W::I32Const(2));
            f.instruction(&W::I32Shl);
            f.instruction(&W::I32Add);
            f.instruction(&W::LocalSet(L_T1));
            emit_watch_store_inline(f, base, L_T1, offset, 4, index);
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::GlobalGet(abi::reg_global(2)));
            f.instruction(&W::I32Store(MemArg { offset: offset as u64, align: 0, memory_index: 0 }));
            f.instruction(&W::I32Const(0));
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            f.instruction(&W::End); // the index guard's `if`
            f.instruction(&W::End); // the pointer guard's `if`
            return;
        }
        Some(InlineLowering::VfpRun { offset, count, limit }) => {
            emit_pointer_guard(f, base, limit, index);
            // *(u32 *)(r0 + offset + 4*i) = raw bits of s_i, for i in 0..count. The bits
            // are stored as they sit in the argument globals - no float op on either path,
            // so there is nothing to round differently from the handler's `to_bits()`.
            emit_watch_store_inline(f, base, L_T0, offset, count * 4, index);
            for i in 0..count {
                f.instruction(&W::LocalGet(L_T0));
                f.instruction(&W::GlobalGet(abi::vfp_s_global(i as u8)));
                f.instruction(&W::I32Store(MemArg {
                    offset: (offset + i * 4) as u64,
                    align: 0,
                    memory_index: 0,
                }));
            }
            // The handler returns 0, and the guarded path is the one it would have taken.
            f.instruction(&W::I32Const(0));
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            f.instruction(&W::End);
            return;
        }
        Some(InlineLowering::ArgRun { offset, count, limit, sp_limit }) => {
            emit_pointer_guard(f, base, limit, index);
            // A run that reaches past r3 reads the guest stack, so sp gets the same guard
            // the destination pointer gets: a thread with a garbage sp falls back to the
            // handler (whose `read_u32` defines that case) instead of trapping here.
            if let Some(sp_limit) = sp_limit {
                f.instruction(&W::GlobalGet(abi::reg_global(abi::SP)));
                f.instruction(&W::I32Const(base as i32));
                f.instruction(&W::I32Sub);
                f.instruction(&W::LocalTee(L_T1));
                f.instruction(&W::I32Const(sp_limit as i32));
                f.instruction(&W::I32GtU);
                f.instruction(&W::If(BlockType::Empty));
                f.instruction(&W::I32Const(index as i32));
                f.instruction(&W::Call(IMPORT_FUNC));
                f.instruction(&W::Else);
            }
            // *(u32 *)(r0 + offset + 4*i) = argument i+1: r1..r3, then the stack words the
            // AAPCS spilled, read exactly where `GuestCtx::arg` reads them.
            emit_watch_store_inline(f, base, L_T0, offset, count * 4, index);
            for i in 0..count {
                f.instruction(&W::LocalGet(L_T0));
                let arg = i + 1;
                if arg <= 3 {
                    f.instruction(&W::GlobalGet(abi::reg_global(arg as usize)));
                } else {
                    f.instruction(&W::LocalGet(L_T1));
                    f.instruction(&W::I32Load(MemArg {
                        offset: ((arg - 4) * 4) as u64,
                        align: 0,
                        memory_index: 0,
                    }));
                }
                f.instruction(&W::I32Store(MemArg {
                    offset: (offset + i * 4) as u64,
                    align: 0,
                    memory_index: 0,
                }));
            }
            f.instruction(&W::I32Const(0));
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            if sp_limit.is_some() {
                f.instruction(&W::End); // the sp guard's `if`
            }
            f.instruction(&W::End); // the pointer guard's `if`
            return;
        }
        Some(InlineLowering::ArgCopyIndexed { offset, stride, count, words, limit, src_limit }) => {
            emit_pointer_guard(f, base, limit, index);
            // The destination is in range. Three more conditions have to hold before this can
            // be a copy, and they are combined into ONE branch so the fallback is a single
            // `call` rather than three nested ones: the sampler unit must be inside the array,
            // and the source pointer must be non-null AND in range. Every one of them is a
            // case the handler defines - an out-of-range unit is REPORTED, a null texture
            // UNBINDS - so falling back is not a safety net here, it is the specification.
            //
            // r1 < count
            f.instruction(&W::GlobalGet(abi::reg_global(1)));
            f.instruction(&W::I32Const(count as i32));
            f.instruction(&W::I32LtU);
            // r2 != 0
            f.instruction(&W::GlobalGet(abi::reg_global(2)));
            f.instruction(&W::I32Const(0));
            f.instruction(&W::I32Ne);
            f.instruction(&W::I32And);
            // (r2 - base) <= src_limit, the same single unsigned compare the destination
            // guard uses, and it rejects a below-image pointer by wrapping.
            f.instruction(&W::GlobalGet(abi::reg_global(2)));
            f.instruction(&W::I32Const(base as i32));
            f.instruction(&W::I32Sub);
            f.instruction(&W::LocalTee(L_T1));
            f.instruction(&W::I32Const(src_limit as i32));
            f.instruction(&W::I32LeU);
            f.instruction(&W::I32And);
            f.instruction(&W::If(BlockType::Empty));
            // dst = (r0 - base) + offset + r1 * stride, held in T2 because every store below
            // reads it. `offset` rides in each store's MemArg, so T2 is the slot base.
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::GlobalGet(abi::reg_global(1)));
            f.instruction(&W::I32Const(stride as i32));
            f.instruction(&W::I32Mul);
            f.instruction(&W::I32Add);
            f.instruction(&W::LocalSet(L_T2));
            // The whole slot is contiguous - the source address, `words` control words and the
            // provenance word - so ONE watchpoint test covers every store below.
            emit_watch_store_inline(f, base, L_T2, offset, 4 * (words + 2), index);
            f.instruction(&W::LocalGet(L_T2));
            // dst[0] = r2 - the source address, kept for IDENTITY only.
            f.instruction(&W::GlobalGet(abi::reg_global(2)));
            f.instruction(&W::I32Store(MemArg { offset: offset as u64, align: 0, memory_index: 0 }));
            // dst[1 + k] = *(u32 *)(r2 + 4k) - the control words, copied BY VALUE at the
            // moment of the bind, which is the whole reason this is a copy form.
            for k in 0..words {
                f.instruction(&W::LocalGet(L_T2));
                f.instruction(&W::LocalGet(L_T1));
                f.instruction(&W::I32Load(MemArg { offset: (k * 4) as u64, align: 0, memory_index: 0 }));
                f.instruction(&W::I32Store(MemArg {
                    offset: (offset + 4 + k * 4) as u64,
                    align: 0,
                    memory_index: 0,
                }));
            }
            // dst[words + 1] = 0 - "not from a precomputed state". Written, not left alone:
            // the slot is reused, and a unit bound by a precomputed state and then re-bound
            // directly would otherwise keep the old provenance for the rest of the run.
            f.instruction(&W::LocalGet(L_T2));
            f.instruction(&W::I32Const(0));
            f.instruction(&W::I32Store(MemArg {
                offset: (offset + 4 + words * 4) as u64,
                align: 0,
                memory_index: 0,
            }));
            f.instruction(&W::I32Const(0));
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            f.instruction(&W::Else);
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FUNC));
            f.instruction(&W::End); // the combined index/source guard
            f.instruction(&W::End); // the destination pointer guard
            return;
        }
        Some(InlineLowering::KMutex { layout, thread_off, table_off, mask, lock }) => {
            // The ENTRY, as a linear-memory offset: `table_off + (r0 & mask) * 16`. There is
            // no pointer guard because there is no guest pointer - the table sits inside a
            // page this module reserved, and the mask keeps every index inside it. What makes
            // the form exact is the entry's own `id == r0` term, which sends a uid that
            // collided with another mutex's entry to the handler, where that mutex's state is.
            f.instruction(&W::GlobalGet(abi::reg_global(0)));
            f.instruction(&W::I32Const(mask as i32));
            f.instruction(&W::I32And);
            f.instruction(&W::I32Const(crate::MUTEX_ENTRY_BYTES as i32));
            f.instruction(&W::I32Mul);
            f.instruction(&W::I32Const(table_off as i32));
            f.instruction(&W::I32Add);
            f.instruction(&W::LocalSet(L_T0));
            emit_lock_take(f, layout, thread_off, lock, false, base, index);
            f.instruction(&W::End); // the predicate's `if`
            return;
        }
        Some(InlineLowering::LwMutex { layout, thread_off, limit, lock }) => {
            emit_pointer_guard(f, base, limit, index);
            emit_lock_take(f, layout, thread_off, lock, true, base, index);
            f.instruction(&W::End); // the predicate's `if`
            f.instruction(&W::End); // the pointer guard's `if`
            return;
        }
        Some(InlineLowering::LwMutexSmp { layout, limit, lock }) => {
            emit_pointer_guard(f, base, limit, index);
            // An atomic access to a misaligned address TRAPS, so alignment is its own guard
            // ahead of every word read - not a term of the predicate, whose loads would all
            // run before the `and` could refuse.
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Const(3));
            f.instruction(&W::I32And);
            f.instruction(&W::If(BlockType::Empty));
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FUNC));
            f.instruction(&W::Else);
            emit_lock_take_smp(f, layout, lock, base, index);
            f.instruction(&W::End); // the alignment `if`
            f.instruction(&W::End); // the pointer guard's `if`
            return;
        }
        Some(InlineLowering::ReserveUniforms { layout: l, limit, prog_limit, out_limit }) => {
            emit_pointer_guard(f, base, limit, index);
            // The context block is in range, so its words may be READ - but nothing may be
            // read through the bound program handle until that pointer is bounded too.
            // Hence two nested guards rather than one predicate: the second loads the
            // handle out of the block (which the first just made safe) and bounds it and
            // the out-parameter together, so the fallback is still a single `call`.
            //
            // t1 = (u32_at(r0 + program) - base), t2 = (r1 - base).
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Load(word_at(l.ctx_program)));
            f.instruction(&W::I32Const(base as i32));
            f.instruction(&W::I32Sub);
            f.instruction(&W::LocalTee(L_T1));
            f.instruction(&W::I32Const(prog_limit as i32));
            f.instruction(&W::I32LeU);
            f.instruction(&W::GlobalGet(abi::reg_global(1)));
            f.instruction(&W::I32Const(base as i32));
            f.instruction(&W::I32Sub);
            f.instruction(&W::LocalTee(L_T2));
            f.instruction(&W::I32Const(out_limit as i32));
            f.instruction(&W::I32LeU);
            f.instruction(&W::I32And);
            f.instruction(&W::If(BlockType::Empty));
            // t3 = the ALIGNED cursor, which is both the block this call hands back and the
            // base the new cursor is computed from. Read once into a local because the
            // predicate below tests it twice and the body writes it three times.
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Load(word_at(l.ctx_ring_cursor)));
            f.instruction(&W::I32Const((l.align - 1) as i32));
            f.instruction(&W::I32Add);
            f.instruction(&W::I32Const(!(l.align - 1) as i32));
            f.instruction(&W::I32And);
            f.instruction(&W::LocalSet(L_T3));

            // The predicate, built on the stack. Every term is a comparison, so each leaves
            // exactly 0 or 1 and the combining `and`s are bitwise-safe.
            //
            // This is a context block we laid out...
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Load(word_at(l.ctx_magic_at)));
            f.instruction(&W::I32Const(l.ctx_magic as i32));
            f.instruction(&W::I32Eq);
            // ...bound to a program handle we created. This is also the term that covers
            // "nothing is bound", which reads as a handle of 0.
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Load(word_at(l.prog_magic_at)));
            f.instruction(&W::I32Const(l.prog_magic as i32));
            f.instruction(&W::I32Eq);
            f.instruction(&W::I32And);
            // ...with a ring attached. Only the host can allocate one, so a context without
            // one belongs to the handler.
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Load(word_at(l.ctx_ring_base)));
            f.instruction(&W::I32Eqz);
            f.instruction(&W::I32Eqz);
            f.instruction(&W::I32And);
            // ...and the cursor is inside that ring. Not redundant with the fit below: it
            // is what makes the fit's subtraction meaningful, and it rejects a cursor word
            // the guest has scribbled over (its own block, so it can) instead of computing
            // a wild address from it.
            f.instruction(&W::LocalGet(L_T3));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Load(word_at(l.ctx_ring_base)));
            f.instruction(&W::I32GeU);
            f.instruction(&W::I32And);
            f.instruction(&W::LocalGet(L_T3));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Load(word_at(l.ctx_ring_end)));
            f.instruction(&W::I32LeU);
            f.instruction(&W::I32And);
            // ...and this reserve FITS in what is left. Written as `alloc <= end - cur`
            // rather than `cur + alloc <= end` so no sum can wrap past the end and pass;
            // the `cur <= end` term above is what makes the subtraction safe. A scene that
            // overruns the ring goes to the handler, which WRAPS and reports the aliasing
            // once - inlining that would make a real fidelity loss silent.
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Load(word_at(l.prog_alloc)));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Load(word_at(l.ctx_ring_end)));
            f.instruction(&W::LocalGet(L_T3));
            f.instruction(&W::I32Sub);
            f.instruction(&W::I32LeU);
            f.instruction(&W::I32And);

            f.instruction(&W::If(BlockType::Empty));
            // The bump. Loaded, computed and stored with no loop and no call in between, so
            // neither engine can preempt between reading the cursor and writing it back.
            //
            // No dirty-map stamp on any of these: like every other storing form, they write
            // into structures the guest handed to GXM as private state - its context block
            // and its own out-parameter - which are never a texture's bytes. See
            // `emit_dirty_range` for the rule and why widening it needs a reason.
            emit_watch_store_inline(f, base, L_T0, l.ctx_ring_cursor, 4, index);
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T3));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Load(word_at(l.prog_alloc)));
            f.instruction(&W::I32Add);
            f.instruction(&W::I32Store(word_at(l.ctx_ring_cursor)));
            // What was handed out, so the DRAW can read the uniforms the guest is about to
            // write into it: the buffer, the size it was sized for, and the program that
            // sizing came from (which is how a draw tells a stale binding from its own).
            // The three words are contiguous, so one watchpoint test covers all of them.
            emit_watch_store_inline(f, base, L_T0, l.record, 12, index);
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T3));
            f.instruction(&W::I32Store(word_at(l.record)));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Load(word_at(l.prog_size)));
            f.instruction(&W::I32Store(word_at(l.record + 4)));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Load(word_at(l.prog_header)));
            f.instruction(&W::I32Store(word_at(l.record + 8)));
            // *uniformBuffer = the block, which is the call's whole out-parameter.
            emit_watch_store_inline(f, base, L_T2, 0, 4, index);
            f.instruction(&W::LocalGet(L_T2));
            f.instruction(&W::LocalGet(L_T3));
            f.instruction(&W::I32Store(mem_arg()));
            // The handler returns 0, and the guarded path is the one it would have taken.
            f.instruction(&W::I32Const(0));
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            f.instruction(&W::Else);
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FUNC));
            f.instruction(&W::End); // the predicate's `if`
            f.instruction(&W::Else);
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FUNC));
            f.instruction(&W::End); // the handle/out-pointer guard
            f.instruction(&W::End); // the context pointer guard
            return;
        }
        Some(InlineLowering::SetAllUniformBuffers { layout: l, st_limit, src_limit, blk_limit }) => {
            // >>> BILLED EXACTLY WHAT THE IMPORT CALL IT REPLACES IS BILLED: TWO OPERATORS.
            //
            // The fuel counter is the game clock, and an inline form that tolls its guards and
            // its copy bills the guest ~35 operators where the `i32.const; call` it stands in
            // for billed 2. MEASURED: the tolled `DelayYield` body moved a football title's
            // desktop timeline ~800 frames, and the first (tolled) build of THIS form landed a
            // baseball title's browser run at a different scene 2,700 frames off its control
            // at the same frame index. So every guard, load and the copy are untolled host
            // bookkeeping (attributed to the work counter, as `MirrorParking`'s guard is), and
            // the two operators that ARE billed are the return-value store on the inline arm
            // and the `i32.const; call` on the fallback arm - both arms bill 2, as before.
            let mark = f.unbilled_mark();
            // t0 = the state struct, rebased and bounded; out of range runs the handler.
            f.untolled(&W::GlobalGet(abi::reg_global(0)));
            f.untolled(&W::I32Const(base as i32));
            f.untolled(&W::I32Sub);
            f.untolled(&W::LocalTee(L_T0));
            f.untolled(&W::I32Const(st_limit as i32));
            f.untolled(&W::I32GtU);
            f.untolled(&W::If(BlockType::Empty));
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FUNC));
            f.untolled(&W::Else);
            // t1 = the source array, rebased; its bound admits the whole `bytes` read. A tail
            // that runs past guest memory is the handler's case (it reads zeros there), so
            // the guard sends it back rather than trapping on the load.
            f.untolled(&W::GlobalGet(abi::reg_global(1)));
            f.untolled(&W::I32Const(base as i32));
            f.untolled(&W::I32Sub);
            f.untolled(&W::LocalTee(L_T1));
            f.untolled(&W::I32Const(src_limit as i32));
            f.untolled(&W::I32GtU);
            f.untolled(&W::If(BlockType::Empty));
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FUNC));
            f.untolled(&W::Else);
            // The predicate: a state struct this engine stamped for this stage, whose
            // arrays block is non-zero (an unstamped or blockless struct is the handler's
            // case - it allocates) and in range for the whole table. Every term is a
            // comparison, so the combining `and`s are bitwise-safe.
            f.untolled(&W::LocalGet(L_T0));
            f.untolled(&W::I32Load(word_at(l.st_magic_at)));
            f.untolled(&W::I32Const(l.st_magic as i32));
            f.untolled(&W::I32Eq);
            f.untolled(&W::LocalGet(L_T0));
            f.untolled(&W::I32Load(word_at(l.st_block_at)));
            f.untolled(&W::I32Const(0));
            f.untolled(&W::I32Ne);
            f.untolled(&W::I32And);
            // t2 = the arrays block, rebased.
            f.untolled(&W::LocalGet(L_T0));
            f.untolled(&W::I32Load(word_at(l.st_block_at)));
            f.untolled(&W::I32Const(base as i32));
            f.untolled(&W::I32Sub);
            f.untolled(&W::LocalTee(L_T2));
            f.untolled(&W::I32Const(blk_limit as i32));
            f.untolled(&W::I32LeU);
            f.untolled(&W::I32And);
            f.untolled(&W::If(BlockType::Empty));
            // The copy: the whole table, wholesale, exactly as the handler's one
            // `write_bytes` lands it. No dirty-map stamp: the block is this engine's own
            // heap bookkeeping, never a texture's bytes - see `emit_dirty_range`.
            emit_watch_store_inline(f, base, L_T2, l.table_at, l.bytes, index);
            f.untolled(&W::LocalGet(L_T2));
            f.untolled(&W::I32Const(l.table_at as i32));
            f.untolled(&W::I32Add);
            emit_host_off(f);
            f.untolled(&W::LocalGet(L_T1));
            emit_host_off(f);
            f.untolled(&W::I32Const(l.bytes as i32));
            f.untolled(&W::MemoryCopy { src_mem: 0, dst_mem: 0 });
            // The handler returns 0, and the guarded path is the one it would have taken.
            // These two are the inline arm's whole bill.
            f.instruction(&W::I32Const(0));
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            f.untolled(&W::Else);
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FUNC));
            f.untolled(&W::End); // the predicate
            f.untolled(&W::End); // the source guard
            f.untolled(&W::End); // the struct guard
            f.charge_unbilled_work(mark);
            return;
        }
        Some(InlineLowering::BindState { layout: l, ctx_limit, st_limit, blk_limit }) => {
            emit_pointer_guard(f, base, ctx_limit, index);
            // >>> THE NULL-STATE ARM FIRST, because on a real title it is most of the
            // traffic: a race UNBINDS the precomputed state between draw batches, so the
            // bind arrives with state = 0 twenty-plus times a frame. The handler's null
            // arm is as pure as the copy: the fragment bind does NOTHING but return
            // success, and the vertex bind zeroes the stage's table and record.
            f.instruction(&W::GlobalGet(abi::reg_global(1)));
            f.instruction(&W::I32Eqz);
            f.instruction(&W::If(BlockType::Empty));
            if l.has_prog {
                // Fragment: the handler returns without touching the context at all.
                f.instruction(&W::I32Const(0));
                f.instruction(&W::GlobalSet(abi::reg_global(0)));
            } else {
                // Vertex: the whole table and the record go to zero - but only through a
                // context this engine stamped; anything else runs the handler, which owns
                // the no-context report.
                f.instruction(&W::LocalGet(L_T0));
                f.instruction(&W::I32Load(word_at(l.ctx_magic_at)));
                f.instruction(&W::I32Const(l.ctx_magic as i32));
                f.instruction(&W::I32Eq);
                f.instruction(&W::If(BlockType::Empty));
                // >>> THE TABLE IS CLEARED ONLY WHERE THE HANDLER CLEARS IT - the wholesale
                // copy arm. Under the per-slot copy the handler's null arm copies an all-zero
                // table slot by slot and therefore writes NOTHING, so the direct
                // `sceGxmSetVertexUniformBuffer` bindings survive the unbind. This arm used to
                // zero them anyway: MEASURED on a football title, every draw that followed a
                // null state bind lost its buffers and was DROPPED (10 withheld-window drops
                // and 14 unbound-SA draws on the inlined build, ZERO with the imports not
                // inlined) - an inline form leaving different state from its handler.
                if l.copy_slot_stride == 0 {
                    emit_watch_store_inline(f, base, L_T0, l.copy_dst, l.copy_bytes, index);
                    f.instruction(&W::LocalGet(L_T0));
                    f.instruction(&W::I32Const(l.copy_dst as i32));
                    f.instruction(&W::I32Add);
                    emit_host_off(f);
                    f.instruction(&W::I32Const(0));
                    f.instruction(&W::I32Const(l.copy_bytes as i32));
                    f.instruction(&W::MemoryFill(0));
                }
                emit_watch_store_inline(f, base, L_T0, l.ctx_record, 12, index);
                for w in 0..3u32 {
                    f.instruction(&W::LocalGet(L_T0));
                    f.instruction(&W::I32Const(0));
                    f.instruction(&W::I32Store(word_at(l.ctx_record + w * 4)));
                }
                f.instruction(&W::I32Const(0));
                f.instruction(&W::GlobalSet(abi::reg_global(0)));
                f.instruction(&W::Else);
                f.instruction(&W::I32Const(index as i32));
                f.instruction(&W::Call(IMPORT_FUNC));
                f.instruction(&W::End); // the null arm's magic check
            }
            f.instruction(&W::Else);
            // The STATE STRUCT pointer next: nothing may be read through it until it is
            // bounded, and the arrays-block pointer lives inside it - hence a nested guard,
            // exactly the reserve form's shape. t1 = r1 - base.
            f.instruction(&W::GlobalGet(abi::reg_global(1)));
            f.instruction(&W::I32Const(base as i32));
            f.instruction(&W::I32Sub);
            f.instruction(&W::LocalTee(L_T1));
            f.instruction(&W::I32Const(st_limit as i32));
            f.instruction(&W::I32GtU);
            f.instruction(&W::If(BlockType::Empty));
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FUNC));
            f.instruction(&W::Else);
            // The predicate: this is a context block we laid out, a state struct this
            // engine initialised (with this packing), and its arrays block is in range.
            // Every term is a comparison, so the combining `and`s are bitwise-safe.
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Load(word_at(l.ctx_magic_at)));
            f.instruction(&W::I32Const(l.ctx_magic as i32));
            f.instruction(&W::I32Eq);
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Load(word_at(l.st_magic_at)));
            f.instruction(&W::I32Const(l.st_magic as i32));
            f.instruction(&W::I32Eq);
            f.instruction(&W::I32And);
            // t2 = the arrays block, rebased; its bound admits the whole copy.
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Load(word_at(l.st_block_at)));
            f.instruction(&W::I32Const(base as i32));
            f.instruction(&W::I32Sub);
            f.instruction(&W::LocalTee(L_T2));
            f.instruction(&W::I32Const(blk_limit as i32));
            f.instruction(&W::I32LeU);
            f.instruction(&W::I32And);
            f.instruction(&W::If(BlockType::Empty));
            // The bulk copy: the state's arrays block lands over the context's own table,
            // wholesale - which is exactly the REPLACE semantics binding a precomputed
            // state has (a unit or buffer the state does not declare must not survive from
            // an earlier direct bind, and the block's unset slots are zero).
            //
            // No dirty-map stamp on any of these: like every other storing form, they
            // write the guest's context block, which is never a texture's bytes - see
            // `emit_dirty_range` for the rule.
            if l.copy_slot_stride == 0 {
                emit_watch_store_inline(f, base, L_T0, l.copy_dst, l.copy_bytes, index);
                f.instruction(&W::LocalGet(L_T0));
                f.instruction(&W::I32Const(l.copy_dst as i32));
                f.instruction(&W::I32Add);
                emit_host_off(f);
                f.instruction(&W::LocalGet(L_T2));
                emit_host_off(f);
                f.instruction(&W::I32Const(l.copy_bytes as i32));
                f.instruction(&W::MemoryCopy { src_mem: 0, dst_mem: 0 });
            } else {
                // >>> PER-SLOT, SKIPPING THE EMPTY ONES. The handler
                // (`bind_precomputed_fragment_state`) walks the same slots with the same test,
                // because a slot of zeros is this engine's own default and not an unbind the
                // guest asked for - see `BindStateLayout::copy_slot_stride`.
                //
                emit_bind_state_slot_copy(f, base, 0, l.copy_dst, l.copy_bytes, l.copy_slot_stride, index);
            }
            // The stage's three-word uniform record: buffer, memoised size, program header.
            emit_watch_store_inline(f, base, L_T0, l.ctx_record, 12, index);
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Load(word_at(l.st_buf_at)));
            f.instruction(&W::I32Store(word_at(l.ctx_record)));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Load(word_at(l.st_size_at)));
            f.instruction(&W::I32Store(word_at(l.ctx_record + 4)));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Load(word_at(l.st_header_at)));
            f.instruction(&W::I32Store(word_at(l.ctx_record + 8)));
            if l.table_bytes != 0 && l.table_slot_stride != 0 {
                // The second copy PER SLOT, skipping empty ones - the vertex state's texture
                // array, see `BindStateLayout::table_slot_stride`.
                emit_bind_state_slot_copy(f, base, l.table_src, l.table_dst, l.table_bytes, l.table_slot_stride, index);
            } else if l.table_bytes != 0 {
                // The non-default uniform-buffer table, WHOLESALE - see
                // `BindStateLayout::table_src`: the handler writes it replace-not-merge.
                emit_watch_store_inline(f, base, L_T0, l.table_dst, l.table_bytes, index);
                f.instruction(&W::LocalGet(L_T0));
                f.instruction(&W::I32Const(l.table_dst as i32));
                f.instruction(&W::I32Add);
                emit_host_off(f);
                f.instruction(&W::LocalGet(L_T2));
                f.instruction(&W::I32Const(l.table_src as i32));
                f.instruction(&W::I32Add);
                emit_host_off(f);
                f.instruction(&W::I32Const(l.table_bytes as i32));
                f.instruction(&W::MemoryCopy { src_mem: 0, dst_mem: 0 });
            }
            if l.has_prog {
                // Binding a fragment state leaves the context bound to its program, so the
                // handle goes where `sceGxmSetFragmentProgram` puts it.
                emit_watch_store_inline(f, base, L_T0, l.ctx_prog, 4, index);
                f.instruction(&W::LocalGet(L_T0));
                f.instruction(&W::LocalGet(L_T1));
                f.instruction(&W::I32Load(word_at(l.st_handle_at)));
                f.instruction(&W::I32Store(word_at(l.ctx_prog)));
            }
            // The handler returns 0, and the guarded path is the one it would have taken.
            f.instruction(&W::I32Const(0));
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            f.instruction(&W::Else);
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FUNC));
            f.instruction(&W::End); // the predicate's `if`
            f.instruction(&W::End); // the state-pointer guard
            f.instruction(&W::End); // the null-state arm's `if`
            f.instruction(&W::End); // the context-pointer guard
            return;
        }
        Some(InlineLowering::SetUniformData { layout: l, bank_off, param_limit, sp_limit, mem_bytes }) => {
            // The PARAMETER pointer first, because everything the predicate tests is read
            // through it - and it is r1, not r0: this call's first argument is the buffer to
            // write. The guard puts its rebased address in T0 and rejects a null (which
            // wraps to a huge value) with the same compare.
            emit_pointer_guard_reg(f, 1, base, param_limit, index);
            // ...then the stack pointer, so the fifth argument can be loaded. Nested rather
            // than folded into the predicate for the same reason the reserve form nests: a
            // word may not be READ through a pointer that is not yet bounded.
            f.instruction(&W::GlobalGet(abi::reg_global(abi::SP)));
            f.instruction(&W::I32Const(base as i32));
            f.instruction(&W::I32Sub);
            f.instruction(&W::LocalTee(L_T3));
            f.instruction(&W::I32Const(sp_limit as i32));
            f.instruction(&W::I32LeU);
            f.instruction(&W::If(BlockType::Empty));
            // t3 = the SOURCE pointer, rebased. t2 = the byte count. t1 = the parameter's
            // resource_index. All three are pure arithmetic over words already in range, so
            // computing them before the predicate cannot fault; a garbage value simply makes
            // the predicate false, because `and` evaluates every term.
            f.instruction(&W::LocalGet(L_T3));
            f.instruction(&W::I32Load(mem_arg()));
            f.instruction(&W::I32Const(base as i32));
            f.instruction(&W::I32Sub);
            f.instruction(&W::LocalSet(L_T3));
            f.instruction(&W::GlobalGet(abi::reg_global(3)));
            f.instruction(&W::I32Const(2));
            f.instruction(&W::I32Shl);
            f.instruction(&W::LocalSet(L_T2));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Load(word_at(l.param_index_at)));
            f.instruction(&W::LocalSet(L_T1));

            // The predicate. Every term is a comparison, so the combining `and`s are
            // bitwise-safe.
            //
            // Not an F16 parameter: two components share a register there, which is a
            // read-modify-write per half and a different program from a byte copy.
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Load(word_at(l.param_packed_at)));
            f.instruction(&W::I32Const(l.type_shift as i32));
            f.instruction(&W::I32ShrU);
            f.instruction(&W::I32Const(l.type_mask as i32));
            f.instruction(&W::I32And);
            f.instruction(&W::I32Const(l.f16_type as i32));
            f.instruction(&W::I32Ne);
            // ...and all three register counts are inside the bank's capacity, INDIVIDUALLY
            // as well as summed. The individual bounds are what make the sum unable to wrap:
            // three values each at most `max_regs` cannot overflow a u32 between them, so
            // the `at + r3 <= max_regs` term below means what it reads as. A negative
            // `resource_index` - which the handler clamps to zero - is rejected by the same
            // unsigned compare, since it reads as a value far above the ceiling.
            // The resource index (in T1), then the two counts the guest passed. Written out
            // rather than looped, because the three operands come from different places and a
            // loop that indexed them by number read as if `1` were a register.
            for term in [Operand::Local(L_T1), Operand::Reg(2), Operand::Reg(3)] {
                match term {
                    Operand::Local(l) => f.instruction(&W::LocalGet(l)),
                    Operand::Reg(r) => f.instruction(&W::GlobalGet(abi::reg_global(r))),
                };
                f.instruction(&W::I32Const(l.max_regs as i32));
                f.instruction(&W::I32LeU);
                f.instruction(&W::I32And);
            }
            // ...and the write ENDS inside it. Past the ceiling the handler writes the
            // buffer but drops the bank, and two destinations disagreeing is exactly the
            // case to leave in one place.
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::GlobalGet(abi::reg_global(2)));
            f.instruction(&W::I32Add);
            f.instruction(&W::GlobalGet(abi::reg_global(3)));
            f.instruction(&W::I32Add);
            f.instruction(&W::I32Const(l.max_regs as i32));
            f.instruction(&W::I32LeU);
            f.instruction(&W::I32And);
            // ...and a bank exists, and is where we think it is. It is the host's own
            // allocation, so this bound can only fail on a host that published something
            // else - but a form that writes 16 KB through a pointer checks the pointer.
            f.instruction(&W::I32Const(0));
            f.instruction(&W::I32Load(MemArg { offset: bank_off, align: 0, memory_index: 0 }));
            f.instruction(&W::I32Const(base as i32));
            f.instruction(&W::I32Sub);
            f.instruction(&W::I32Const(mem_bytes.saturating_sub(4).saturating_sub(l.bank_top()) as i32));
            f.instruction(&W::I32LeU);
            f.instruction(&W::I32And);
            f.instruction(&W::I32Const(0));
            f.instruction(&W::I32Load(MemArg { offset: bank_off, align: 0, memory_index: 0 }));
            f.instruction(&W::I32Const(0));
            f.instruction(&W::I32Ne);
            f.instruction(&W::I32And);
            // ...and both ends of the copy fit. `mem_bytes - bytes` cannot wrap: `r3` is
            // already bounded above, so `bytes` is at most `4 * max_regs`.
            f.instruction(&W::LocalGet(L_T3));
            f.instruction(&W::I32Const(mem_bytes as i32));
            f.instruction(&W::LocalGet(L_T2));
            f.instruction(&W::I32Sub);
            f.instruction(&W::I32LeU);
            f.instruction(&W::I32And);
            // The destination reaches `at * 4` past r0 as well as `bytes`, so its bound
            // carries both.
            f.instruction(&W::GlobalGet(abi::reg_global(0)));
            f.instruction(&W::I32Const(base as i32));
            f.instruction(&W::I32Sub);
            f.instruction(&W::I32Const(mem_bytes as i32));
            f.instruction(&W::LocalGet(L_T2));
            f.instruction(&W::I32Sub);
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::GlobalGet(abi::reg_global(2)));
            f.instruction(&W::I32Add);
            f.instruction(&W::I32Const(2));
            f.instruction(&W::I32Shl);
            f.instruction(&W::I32Sub);
            f.instruction(&W::I32LeU);
            f.instruction(&W::I32And);

            f.instruction(&W::If(BlockType::Empty));
            // In. t1 becomes the BYTE offset of the first register written, and t0 - whose
            // parameter pointer is finished with - becomes the rebased destination, because
            // the dirty stamp and the store watchpoint both need it in a local.
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::GlobalGet(abi::reg_global(2)));
            f.instruction(&W::I32Add);
            f.instruction(&W::I32Const(2));
            f.instruction(&W::I32Shl);
            f.instruction(&W::LocalSet(L_T1));
            f.instruction(&W::GlobalGet(abi::reg_global(0)));
            f.instruction(&W::I32Const(base as i32));
            f.instruction(&W::I32Sub);
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Add);
            f.instruction(&W::LocalSet(L_T0));
            // The guest's uniform buffer is wherever the guest put it, so unlike the context
            // block this form has no argument for skipping the dirty map - the same position
            // `emit_dirty_range`'s rule puts `sceClibMemcpy` in. Stamped BEFORE the bytes
            // move, so a reader that races the copy sees the page marked early rather than
            // late. The BANK is not stamped: it is the engine's own allocation and no
            // texture snapshot can be looking at it.
            emit_dirty_range(f, L_T0, L_T2);
            emit_watch_store_extent(f, base, WatchExtent::Local(L_T2), BULK_WATCH_TAG | index);
            f.instruction(&W::LocalGet(L_T0));
            emit_host_off(f);
            f.instruction(&W::LocalGet(L_T3));
            emit_host_off(f);
            f.instruction(&W::LocalGet(L_T2));
            f.instruction(&W::MemoryCopy { src_mem: 0, dst_mem: 0 });
            // ...and the same bytes into the fallback bank, which is what a draw reads when
            // no default uniform buffer is bound for its stage. t0 is reused again, now as
            // the bank's rebased address.
            f.instruction(&W::I32Const(0));
            f.instruction(&W::I32Load(MemArg { offset: bank_off, align: 0, memory_index: 0 }));
            f.instruction(&W::I32Const(base as i32));
            f.instruction(&W::I32Sub);
            f.instruction(&W::LocalTee(L_T0));
            f.instruction(&W::I32Const(l.bank_data_at as i32));
            f.instruction(&W::I32Add);
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Add);
            emit_host_off(f);
            f.instruction(&W::LocalGet(L_T3));
            emit_host_off(f);
            f.instruction(&W::LocalGet(L_T2));
            f.instruction(&W::MemoryCopy { src_mem: 0, dst_mem: 0 });
            // The high-water mark, in REGISTERS, raised but never lowered - two calls
            // setting different uniforms must leave both readable, which is what the guest's
            // own buffer does. The gap below `at` is already zero, because the scene's
            // `clear_sa_bank` left it that way.
            f.instruction(&W::LocalGet(L_T1));
            f.instruction(&W::I32Const(2));
            f.instruction(&W::I32ShrU);
            f.instruction(&W::GlobalGet(abi::reg_global(3)));
            f.instruction(&W::I32Add);
            f.instruction(&W::LocalTee(L_T2));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Load(word_at(l.bank_len_at)));
            f.instruction(&W::I32GtU);
            f.instruction(&W::If(BlockType::Empty));
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::LocalGet(L_T2));
            f.instruction(&W::I32Store(word_at(l.bank_len_at)));
            f.instruction(&W::End);
            f.instruction(&W::I32Const(0));
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            f.instruction(&W::Else);
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FUNC));
            f.instruction(&W::End); // the predicate's `if`
            f.instruction(&W::Else);
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FUNC));
            f.instruction(&W::End); // the stack-pointer guard
            f.instruction(&W::End); // the parameter pointer guard
            return;
        }
        Some(InlineLowering::Bulk { kind, mem_bytes }) => {
            emit_bulk_guard(f, base, mem_bytes, kind, index);
            // In range. The dirty stamp goes FIRST for the writing kinds, so a reader that
            // races the copy sees the page marked before any of its bytes change rather
            // than after some of them have - the same order `emit_dirty_mark` uses, and the
            // same reason.
            if kind.writes() {
                emit_dirty_range(f, L_T0, L_T2);
                // The store watchpoint over the SAME extent the dirty stamp just marked. A
                // bulk primitive is the one write in the engine that neither watchpoint could
                // see (see `emit_watch_store_extent`), and its silence reads as "nobody writes
                // this buffer". `func_addr` is the import index rather than a guest address
                // because an inlined import has no call site of its own; it is tagged so the
                // `svc` handler still recognises it as a trace selector.
                emit_watch_store_extent(f, base, WatchExtent::Local(L_T2), BULK_WATCH_TAG | index);
            }
            match kind {
                BulkKind::Copy => {
                    // memmove(dst, src, len). `memory.copy` is specified to behave as if
                    // the source were read in full before the destination is written, which
                    // is exactly what the handler's read-then-write does - so the two agree
                    // on an OVERLAPPING copy as well as on an ordinary one.
                    f.instruction(&W::LocalGet(L_T0));
                    emit_host_off(f);
                    f.instruction(&W::LocalGet(L_T1));
                    emit_host_off(f);
                    f.instruction(&W::LocalGet(L_T2));
                    f.instruction(&W::MemoryCopy { src_mem: 0, dst_mem: 0 });
                    // r0 is left alone: it is the destination, which is what the handler
                    // returns.
                }
                BulkKind::Fill => {
                    // memset(dst, ch, len). `memory.fill` truncates its value operand to a
                    // byte, which is the handler's `ch as u8`. r1 is passed raw for that
                    // reason - masking it here would be a second spelling of one rule.
                    f.instruction(&W::LocalGet(L_T0));
                    emit_host_off(f);
                    f.instruction(&W::GlobalGet(abi::reg_global(1)));
                    f.instruction(&W::LocalGet(L_T2));
                    f.instruction(&W::MemoryFill(0));
                }
                BulkKind::Compare => {
                    // r0 = 0 up front: it is the answer for equal buffers AND for a zero
                    // length, so the loop only ever has to write the differing case.
                    f.instruction(&W::I32Const(0));
                    f.instruction(&W::GlobalSet(abi::reg_global(0)));
                    // The one form that loops, because a comparison has no bulk instruction
                    // and the count is a runtime value.
                    //
                    // No fuel CHECK is emitted on this back edge, which makes the loop a
                    // region the scheduler cannot preempt. That is deliberate and it is
                    // what the host call already was: a handler runs to completion too.
                    // It cannot livelock, because the trip count is `r2` and the guard
                    // above has already bounded `r2` by the size of guest memory.
                    f.instruction(&W::Block(BlockType::Empty));
                    f.instruction(&W::Loop(BlockType::Empty));
                    // Nothing left to compare: the buffers are equal, and r0 already says so.
                    f.instruction(&W::LocalGet(L_T2));
                    f.instruction(&W::I32Eqz);
                    f.instruction(&W::BrIf(1));
                    // t3 = a[i] - b[i], both ZERO-extended, which is the difference C
                    // requires the sign of and what `crate::mem_compare` computes.
                    f.instruction(&W::LocalGet(L_T0));
                    f.instruction(&W::I32Load8U(mem_arg()));
                    f.instruction(&W::LocalGet(L_T1));
                    f.instruction(&W::I32Load8U(mem_arg()));
                    f.instruction(&W::I32Sub);
                    f.instruction(&W::LocalTee(L_T3));
                    f.instruction(&W::If(BlockType::Empty));
                    f.instruction(&W::LocalGet(L_T3));
                    f.instruction(&W::GlobalSet(abi::reg_global(0)));
                    // Out of the `if`, the `loop` and the `block` at once: the first
                    // difference is the answer and nothing after it is read.
                    f.instruction(&W::Br(2));
                    f.instruction(&W::End); // the difference test
                    // Advance both pointers and count one byte off.
                    f.instruction(&W::LocalGet(L_T0));
                    f.instruction(&W::I32Const(1));
                    f.instruction(&W::I32Add);
                    f.instruction(&W::LocalSet(L_T0));
                    f.instruction(&W::LocalGet(L_T1));
                    f.instruction(&W::I32Const(1));
                    f.instruction(&W::I32Add);
                    f.instruction(&W::LocalSet(L_T1));
                    f.instruction(&W::LocalGet(L_T2));
                    f.instruction(&W::I32Const(1));
                    f.instruction(&W::I32Sub);
                    f.instruction(&W::LocalSet(L_T2));
                    f.instruction(&W::Br(0));
                    f.instruction(&W::End); // the loop
                    f.instruction(&W::End); // the block
                }
            }
            f.instruction(&W::End); // the bulk guard's `if`
            return;
        }
        Some(InlineLowering::GuestScaled { offset, max, shl, limit }) => {
            emit_pointer_guard(f, base, limit, index);
            // In range. Load the word, and hand the CLAMPED case back to the handler:
            // `word > max` is exactly where `read(p).min(cap) * k` stops being a shift.
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Load(MemArg { offset: offset as u64, align: 0, memory_index: 0 }));
            f.instruction(&W::LocalTee(L_T1));
            f.instruction(&W::I32Const(max as i32));
            f.instruction(&W::I32GtU);
            f.instruction(&W::If(BlockType::Empty));
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FUNC));
            f.instruction(&W::Else);
            f.instruction(&W::LocalGet(L_T1));
            if shl != 0 {
                f.instruction(&W::I32Const(shl as i32));
                f.instruction(&W::I32Shl);
            }
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            f.instruction(&W::End);
            f.instruction(&W::End); // the pointer guard's `if`
            return;
        }
        Some(InlineLowering::GuestUnless { offset, shift, mask, guard_offset, guard_mask, guard_value, limit }) => {
            emit_pointer_guard(f, base, limit, index);
            // In range. The guard word first: where it matches, the field's bits mean
            // something else and only the handler defines the answer.
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Load(MemArg { offset: guard_offset as u64, align: 0, memory_index: 0 }));
            f.instruction(&W::I32Const(guard_mask as i32));
            f.instruction(&W::I32And);
            f.instruction(&W::I32Const(guard_value as i32));
            f.instruction(&W::I32Eq);
            f.instruction(&W::If(BlockType::Empty));
            f.instruction(&W::I32Const(index as i32));
            f.instruction(&W::Call(IMPORT_FUNC));
            f.instruction(&W::Else);
            f.instruction(&W::LocalGet(L_T0));
            f.instruction(&W::I32Load(MemArg { offset: offset as u64, align: 0, memory_index: 0 }));
            if shift != 0 {
                f.instruction(&W::I32Const(shift as i32));
                f.instruction(&W::I32ShrU);
            }
            if mask != u32::MAX {
                f.instruction(&W::I32Const(mask as i32));
                f.instruction(&W::I32And);
            }
            f.instruction(&W::GlobalSet(abi::reg_global(0)));
            f.instruction(&W::End);
            f.instruction(&W::End); // the pointer guard's `if`
            return;
        }
        Some(InlineLowering::Guest { offset, shift, mask, plus, limit }) => {
            (offset, shift, mask, plus, limit)
        }
    };
    emit_pointer_guard(f, base, limit, index);
    f.instruction(&W::LocalGet(L_T0));
    f.instruction(&W::I32Load(MemArg { offset: offset as u64, align: 0, memory_index: 0 }));
    if shift != 0 {
        f.instruction(&W::I32Const(shift as i32));
        f.instruction(&W::I32ShrU);
    }
    if mask != u32::MAX {
        f.instruction(&W::I32Const(mask as i32));
        f.instruction(&W::I32And);
    }
    // The bias, dropped entirely when it is zero - so every form that had no bias before
    // this existed still emits exactly the instructions it did.
    if plus != 0 {
        f.instruction(&W::I32Const(plus as i32));
        f.instruction(&W::I32Add);
    }
    f.instruction(&W::GlobalSet(abi::reg_global(0)));
    f.instruction(&W::End);
}

/// The body of a field setter, inside its guards: `*(u32 *)(r0 + offset) =
/// (old & !(mask << shift)) | ((r1 & mask) << shift); r0 = 0`, with the rebased pointer in
/// `L_T0`.
fn emit_field_store(f: &mut Body, base: u32, offset: u32, shift: u32, mask: u32, index: u32) {
    // The address is pushed once for the store and once for the load inside it, rather than
    // parked in a local, because `L_T0` already holds it and a second `local.get` is what
    // the reading forms cost too.
    emit_watch_store_inline(f, base, L_T0, offset, 4, index);
    f.instruction(&W::LocalGet(L_T0));
    f.instruction(&W::LocalGet(L_T0));
    f.instruction(&W::I32Load(MemArg { offset: offset as u64, align: 0, memory_index: 0 }));
    f.instruction(&W::I32Const(!(mask << shift) as i32));
    f.instruction(&W::I32And);
    f.instruction(&W::GlobalGet(abi::reg_global(1)));
    f.instruction(&W::I32Const(mask as i32));
    f.instruction(&W::I32And);
    if shift != 0 {
        f.instruction(&W::I32Const(shift as i32));
        f.instruction(&W::I32Shl);
    }
    f.instruction(&W::I32Or);
    f.instruction(&W::I32Store(MemArg { offset: offset as u64, align: 0, memory_index: 0 }));
    // The handler returns 0, and the guarded path is the one it would have taken.
    f.instruction(&W::I32Const(0));
    f.instruction(&W::GlobalSet(abi::reg_global(0)));
}

fn load_op(size: MemSize, signed: bool) -> W<'static> {
    match (size, signed) {
        (MemSize::Byte, false) => W::I32Load8U(mem_arg()),
        (MemSize::Byte, true) => W::I32Load8S(mem_arg()),
        (MemSize::Half, false) => W::I32Load16U(mem_arg()),
        (MemSize::Half, true) => W::I32Load16S(mem_arg()),
        (MemSize::Word, _) => W::I32Load(mem_arg()),
    }
}

fn store_op(size: MemSize) -> W<'static> {
    match size {
        MemSize::Byte => W::I32Store8(mem_arg()),
        MemSize::Half => W::I32Store16(mem_arg()),
        MemSize::Word => W::I32Store(mem_arg()),
    }
}

#[cfg(test)]
mod dirty_run_tests {
    use super::*;
    use crate::ir::{MemSize, VfpReg};

    fn store(base: u8, off: i32, size: MemSize) -> Stmt {
        let addr = if off >= 0 {
            bin_add(Value::Reg(base), Value::Imm(off as u32))
        } else {
            Value::Bin(
                BinOp::Sub,
                Box::new(Value::Reg(base)),
                Box::new(Value::Imm(off.unsigned_abs())),
            )
        };
        Stmt::Store { addr, data: Value::Imm(0), size }
    }

    fn bin_add(a: Value, b: Value) -> Value {
        Value::Bin(BinOp::Add, Box::new(a), Box::new(b))
    }

    /// `plan_dirty_run` needs a `Body` only for its census counters; nothing it decides
    /// depends on one.
    fn plan(stmts: &[Stmt]) -> Vec<bool> {
        let mut f = Body::new();
        plan_dirty_run(&mut f, stmts)
    }

    /// An `stmia r7, {r0-r8}` is nine stores off one base within 36 bytes, and ONE of them
    /// has to carry the mark. This is the whole point of the analysis. (Off SP - a `push` -
    /// none do: see `sp_relative_stores_carry_no_mark`.)
    #[test]
    fn a_store_multiple_marks_once() {
        let mut stmts = vec![Stmt::SetReg(
            7,
            Value::Bin(BinOp::Sub, Box::new(Value::Reg(7)), Box::new(Value::Imm(36))),
        )];
        for i in 0..9 {
            stmts.push(store(7, i * 4, MemSize::Word));
        }
        let got = plan(&stmts);
        assert!(!got[0], "the base adjust is not a store");
        assert!(!got[1], "the FIRST store carries the mark");
        assert!(got[2..].iter().all(|&c| c), "every later slot is covered by it: {got:?}");
    }

    /// A store whose base is SP carries no mark at all - the host stamps the stacks instead
    /// (`plan_dirty_run`, `vitaslop_runtime::host::GuestStacks`) - core and VFP alike, wherever
    /// it falls in a run, and it neither anchors nor ends the run of another base.
    #[test]
    fn sp_relative_stores_carry_no_mark() {
        let vstore = Stmt::VfpMem { reg: VfpReg::D(8), addr: bin_add(Value::Reg(13), Value::Imm(8)), load: false };
        let got = plan(&[
            store(13, 0, MemSize::Word),
            store(4, 0, MemSize::Word),
            store(13, -64, MemSize::Byte),
            vstore,
            store(4, 4, MemSize::Word),
        ]);
        assert_eq!(got, vec![true, false, true, true, true]);
    }

    /// An extent of at most one page is exactly what the reader's one-page look-below can
    /// absorb - see `plan_dirty_run`. One byte past it must not be covered, because a mark
    /// on the anchor could then be two pages below the store and a reader would miss it.
    #[test]
    fn the_covered_extent_stops_at_one_page() {
        // 4096 - 4 + 4 == 4096: the last word that fits.
        let ok = plan(&[store(4, 0, MemSize::Word), store(4, 4096 - 4, MemSize::Word)]);
        assert_eq!(ok, vec![false, true], "a 4096-byte extent is coverable");
        let past = plan(&[store(4, 0, MemSize::Word), store(4, 4096 - 3, MemSize::Word)]);
        assert_eq!(past, vec![false, false], "4097 bytes is not");
        let way_past = plan(&[store(4, 0, MemSize::Word), store(4, 65536, MemSize::Word)]);
        assert_eq!(way_past, vec![false, false]);
    }

    /// The anchor must be the LOWEST address of the extent. A store BELOW it is not covered
    /// - the reader looks one page down from its own range, not one page up, so a stamp
    /// above the write is on the wrong side of the question.
    #[test]
    fn a_store_below_the_anchor_is_never_covered() {
        let got = plan(&[store(4, 64, MemSize::Word), store(4, 0, MemSize::Word)]);
        assert_eq!(got, vec![false, false], "the lower store becomes the new anchor");
        // ...and it then covers a later store above IT.
        let three = plan(&[
            store(4, 64, MemSize::Word),
            store(4, 0, MemSize::Word),
            store(4, 8, MemSize::Word),
        ]);
        assert_eq!(three, vec![false, false, true]);
    }

    /// Two bases have no compile-time distance at all.
    #[test]
    fn a_different_base_register_is_never_covered() {
        let got = plan(&[store(4, 0, MemSize::Word), store(5, 4, MemSize::Word)]);
        assert_eq!(got, vec![false, false]);
    }

    /// ...and a write to the base register ends the run, even when the offsets still look
    /// adjacent. This is the failure that would be silent: `stm r0!, {..}` writes r0 and the
    /// next block's `str [r0, #4]` is somewhere else entirely.
    #[test]
    fn writing_the_base_ends_the_run() {
        let got = plan(&[
            store(4, 0, MemSize::Word),
            Stmt::SetReg(4, Value::Imm(0x1234)),
            store(4, 4, MemSize::Word),
        ]);
        assert_eq!(got, vec![false, false, false]);
        // A write to some OTHER register leaves it alone.
        let other = plan(&[
            store(4, 0, MemSize::Word),
            Stmt::SetReg(7, Value::Imm(0x1234)),
            store(4, 4, MemSize::Word),
        ]);
        assert_eq!(other, vec![false, false, true]);
    }

    /// ANY statement that can reach the host ends the run, because the mark carries the
    /// EPOCH as it stood at the anchor and a host call is the only thing that can advance
    /// it. A coalesced mark across one would stamp the new page with the OLD epoch, which
    /// is a snapshot the host believes is still current - stale pixels, frames later.
    #[test]
    fn a_host_reaching_statement_ends_the_run() {
        for crosser in [
            Stmt::Import(3),
            Stmt::Svc(0),
            Stmt::Call { target: 0x8100_0000 },
            Stmt::CallIndirect { addr: Value::Reg(3), set_lr: Some(0) },
            Stmt::Guard(ConditionCode::EQ, Vec::new()),
        ] {
            let got = plan(&[store(4, 0, MemSize::Word), crosser, store(4, 4, MemSize::Word)]);
            assert_eq!(got, vec![false, false, false], "a run may not cross a host call");
        }
    }

    /// A VFP store joins a run (`vpush {d8-d11}` is four of them), and a VFP LOAD does not
    /// break one - it writes no core register, so the base survives it.
    #[test]
    fn vfp_stores_join_the_run_and_vfp_loads_do_not_break_it() {
        let vstore = |off: u32| Stmt::VfpMem {
            reg: VfpReg::D(8),
            addr: bin_add(Value::Reg(7), Value::Imm(off)),
            load: false,
        };
        let got = plan(&[vstore(0), vstore(8), vstore(16)]);
        assert_eq!(got, vec![false, true, true]);
        let with_load = plan(&[
            store(7, 0, MemSize::Word),
            Stmt::VfpMem {
                reg: VfpReg::D(0),
                addr: bin_add(Value::Reg(9), Value::Imm(0)),
                load: true,
            },
            store(7, 4, MemSize::Word),
        ]);
        assert_eq!(with_load, vec![false, false, true]);
    }

    /// An address this analysis cannot place stamps its own page as always, and says nothing
    /// about what follows it.
    #[test]
    fn an_unplaceable_address_marks_itself_and_drops_the_anchor() {
        let dynamic = Stmt::Store {
            addr: Value::Bin(BinOp::Add, Box::new(Value::Reg(4)), Box::new(Value::Reg(5))),
            data: Value::Imm(0),
            size: MemSize::Word,
        };
        let got = plan(&[store(4, 0, MemSize::Word), dynamic, store(4, 4, MemSize::Word)]);
        assert_eq!(got, vec![false, false, false]);
    }

    /// The OFF arm elides nothing at all, which is what makes it a usable negative control.
    #[test]
    fn the_off_arm_covers_nothing() {
        set_dirty_run_marks(false);
        let mut stmts = Vec::new();
        for i in 0..9 {
            stmts.push(store(7, i * 4, MemSize::Word));
        }
        let got = plan(&stmts);
        set_dirty_run_marks(true);
        assert!(got.iter().all(|&c| !c), "VITASLOP_DIRTY_RUN_MARK=0 gives every store its own mark");
    }
}

/// The dispatcher's bucket index names, for every slice, exactly the functions that can start
/// in it - so the narrowed search finds every function the full search would, and nothing is
/// ever looked for outside its own slice.
#[cfg(test)]
mod dispatch_bucket_tests {
    use super::{dispatch_buckets, DISPATCH_BUCKET_SHIFT};

    #[test]
    fn every_function_lies_inside_its_buckets_range() {
        // Irregular gaps, a run of functions inside one slice, empty slices, and an entry
        // exactly on a slice boundary.
        let base = 0x8100_0008u32;
        let mut addrs = vec![base];
        let mut a = base;
        for step in [2u32, 6, 40, 510, 2, 2, 1024, 4096, 506, 6, 30000, 512, 1] {
            a += step * 2;
            addrs.push(a);
        }
        let (b0, buckets) = dispatch_buckets(&addrs).expect("non-empty");
        assert_eq!(b0, base);
        assert_eq!(*buckets.last().unwrap(), addrs.len() as u32, "sentinel");
        for (i, &addr) in addrs.iter().enumerate() {
            let b = ((addr - base) >> DISPATCH_BUCKET_SHIFT) as usize;
            let (lo, hi) = (buckets[b] as usize, buckets[b + 1] as usize);
            assert!(lo <= i && i < hi, "function {i} at {addr:#x} outside bucket {b} [{lo}, {hi})");
        }
        assert!(buckets.windows(2).all(|w| w[0] <= w[1]), "monotone");
        assert!(dispatch_buckets(&[]).is_none());
    }
}
