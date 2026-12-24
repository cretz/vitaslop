//! The console's SHELL side: what a system-mode homebrew - a launcher, a file manager - asks of
//! the system around it rather than of its own process. Which applications are installed, start
//! one, install or delete a package, read the registry, talk to a kernel plugin.
//!
//! # What is real here and what is refused
//! - **Installed applications are real.** The front end says what its library holds
//!   ([`VitaState::add_installed_app`]) and serves each one's files under `ux0:app/<title id>/`,
//!   where a console keeps them; a launch names one of them and the front end starts it.
//! - **Settings are real** as far as this console has them: the registry answers with the same
//!   language, button assignment and user name `sceAppUtilSystemParam*` reports.
//! - **What does not exist is refused, never pretended.** No kernel runs here, so no kernel
//!   plugin loads; no package installer, so an install or a delete fails; the shell's own
//!   databases are not on this memory card, so opening one reports that it cannot be opened.
//!   Each refusal is an error the caller was written to handle, and each says so in the log.

use crate::SvcOutcome;
use crate::host::{FileBacking, GuestCtx, MountedBacking, VitaState};

/// `SCE_APPMGR_ERROR_PARAM` / `SCE_APPMGR_ERROR_NULL_POINTER` (henkaku wiki, SceAppMgr).
const APPMGR_ERROR_PARAM: u32 = 0x8080_2002;
const APPMGR_ERROR_INTERNAL: u32 = 0x8080_2001;
const APPMGR_ERROR_NULL_POINTER: u32 = 0x8080_2016;
/// `SCE_KERNEL_ERROR_ERROR`: the kernel's generic failure, for the libraries here whose own
/// codes are not documented.
const KERNEL_ERROR_ERROR: u32 = 0x8002_0001;
const KERNEL_ERROR_ILLEGAL_ADDR: u32 = 0x8002_0006;
/// `SCE_KERNEL_ERROR_MODULEMGR_{NO_MOD,NOENT,NOEXEC}` (psdevwiki error codes).
const MODULEMGR_NO_MOD: u32 = 0x8002_D011;
const MODULEMGR_NOENT: u32 = 0x8002_D01C;
const MODULEMGR_NOEXEC: u32 = 0x8002_D01E;
/// `TAI_ERROR_SYSTEM`: taiHEN's "the kernel refused".
const TAI_ERROR_SYSTEM: u32 = 0x9001_0000;

/// How long the launching application keeps running after a launch is accepted, in display
/// frames. On a console the call RETURNS and the system switches away behind it, so the caller
/// gets to finish what it does next (write its settings, exit by itself). A host that acted at
/// once would cut that off; one that waited for an exit would wait forever on a caller that
/// relies on being switched away from.
const LAUNCH_GRACE_FRAMES: u64 = 60;

/// One accepted launch, waiting for the front end to act on it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaunchRequest {
    /// The application's title id, as installed.
    pub title_id: String,
    /// The parameter string handed to it, empty when there was none.
    pub param: String,
}

/// Whether a program whose imports have these NIDs can start another application. Only such a
/// program is shown the player's library: opening every installed title costs a boot time that
/// no ordinary game should pay for files it never looks at.
pub fn launches_apps(nids: impl IntoIterator<Item = u32>) -> bool {
    use crate::nid::services as sv;
    nids.into_iter().any(|n| {
        matches!(
            n,
            sv::APPMGR_LAUNCH_APP_BY_URI | sv::APPMGR_LAUNCH_APP_BY_NAME | sv::APPMGR_LAUNCH_APP_BY_NAME2
        )
    })
}

/// What the shell side of the console holds.
#[derive(Default)]
pub struct ShellState {
    /// Installed applications by title id, as [`VitaState::add_installed_app`] registered them.
    apps: Vec<String>,
    /// The launch in progress and the display frame it was accepted on.
    launch: Option<(LaunchRequest, u64)>,
    /// `SceShellUtilLockType` bits currently locked.
    locks: u32,
    /// Registry keys already reported as unknown. A launcher polls some of them every frame.
    unknown_keys: std::collections::BTreeSet<String>,
    /// Live `sqlite3*` handles (every one a FAILED open - see [`sqlite_open_v2`]).
    sqlite: std::collections::HashSet<u32>,
}

impl VitaState {
    /// Install the application `title_id`: its files, served by `backing` under their paths
    /// relative to the application's own root, appear at `ux0:app/<title id>/...`, and a launch
    /// of it is accepted. Call before the guest runs, after the running title's own backing.
    pub fn add_installed_app(&mut self, title_id: &str, backing: Box<dyn FileBacking>) {
        self.set_file_backing(Box::new(MountedBacking::new(
            &format!("ux0:/app/{title_id}"),
            backing,
        )));
        self.note_installed_app(title_id);
    }

    /// Record `title_id` as installed when its files are already served under
    /// `ux0:app/<title id>/` by a backing installed some other way.
    pub fn note_installed_app(&mut self, title_id: &str) {
        if self.installed_app(title_id).is_none() {
            self.shell.apps.push(title_id.to_string());
        }
    }

    /// The installed application `title_id` names, spelled as it was installed.
    pub fn installed_app(&self, title_id: &str) -> Option<&str> {
        self.shell
            .apps
            .iter()
            .find(|a| a.eq_ignore_ascii_case(title_id))
            .map(String::as_str)
    }

    /// The launch the front end should perform NOW, if any: once the launching application has
    /// ended, or has had [`LAUNCH_GRACE_FRAMES`] to do so.
    pub fn take_launch_request(&mut self, frame: u64, finished: bool) -> Option<LaunchRequest> {
        let (_, at) = self.shell.launch.as_ref()?;
        if !finished && frame < at + LAUNCH_GRACE_FRAMES {
            return None;
        }
        self.shell.launch.take().map(|(r, _)| r)
    }

    /// Say once per key that the registry has no value for it.
    fn note_unknown_key(&mut self, category: &str, name: &str) {
        if self.shell.unknown_keys.insert(format!("{category}/{name}")) {
            tracing::warn!(target: "vitaslop::cb", category, name, "a registry key this console has no value for; every read of it fails");
        }
    }

    fn request_launch(&mut self, title_id: &str, param: &str) -> u32 {
        let Some(id) = self.installed_app(title_id).map(str::to_string) else {
            tracing::warn!(target: "vitaslop::cb", title_id, "launch refused: no such application is installed");
            return APPMGR_ERROR_PARAM;
        };
        tracing::info!(target: "vitaslop::status", title_id = id, param, "launching another application");
        let request = LaunchRequest { title_id: id, param: param.to_string() };
        self.shell.launch = Some((request, self.cur_frame()));
        0
    }
}

/// Percent-decode one URI query value.
fn uri_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = (b[i] == b'%')
            .then(|| b.get(i + 1..i + 3))
            .flatten()
            .and_then(|h| std::str::from_utf8(h).ok())
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        match hex {
            Some(v) => {
                out.push(v);
                i += 3;
            }
            None => {
                out.push(b[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `psgm:play?titleid=<id>[&...]` -> the title id and the rest of the query, which is the
/// started application's parameter. `None` for every other URI.
fn parse_play_uri(uri: &str) -> Option<(String, String)> {
    let query = uri.strip_prefix("psgm:play?")?;
    let mut id = None;
    let mut rest = Vec::new();
    for pair in query.split('&') {
        match pair.split_once('=') {
            Some((k, v)) if k.eq_ignore_ascii_case("titleid") => id = Some(uri_decode(v)),
            _ => rest.push(pair),
        }
    }
    Some((id?, rest.join("&")))
}

/// int sceAppMgrLaunchAppByUri(int flags, const char *uri)
///
/// `psgm:play?titleid=` starts an installed application. Every other scheme opens one of the
/// SYSTEM's own (settings, browser, store), which are not on this console.
pub(super) fn launch_app_by_uri(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uri = ctx.arg(1);
    if uri == 0 {
        ctx.ret(APPMGR_ERROR_NULL_POINTER);
        return;
    }
    let uri = ctx.read_cstr(uri, 1024);
    let r = match parse_play_uri(&uri) {
        Some((id, param)) => st.request_launch(&id, &param),
        None => {
            tracing::warn!(target: "vitaslop::cb", uri, "launch refused: the URI opens a system application this console does not have");
            APPMGR_ERROR_PARAM
        }
    };
    ctx.ret(r);
}

/// int sceAppMgrLaunchAppByName(int flags, const char *name, const char *param)
pub(super) fn launch_app_by_name(ctx: &mut GuestCtx, st: &mut VitaState) {
    let (name, param) = (ctx.arg(1), ctx.arg(2));
    launch_named(ctx, st, name, param);
}

/// int sceAppMgrLaunchAppByName2(const char *name, const char *param,
///     SceAppMgrLaunchAppOptParam *optParam)
pub(super) fn launch_app_by_name2(ctx: &mut GuestCtx, st: &mut VitaState) {
    let (name, param) = (ctx.arg(0), ctx.arg(1));
    launch_named(ctx, st, name, param);
}

fn launch_named(ctx: &mut GuestCtx, st: &mut VitaState, name: u32, param: u32) {
    if name == 0 {
        ctx.ret(APPMGR_ERROR_NULL_POINTER);
        return;
    }
    let name = ctx.read_cstr(name, 32);
    let param = if param == 0 { String::new() } else { ctx.read_cstr(param, 1024) };
    let r = st.request_launch(&name, &param);
    ctx.ret(r);
}

/// int sceAppMgrGameDataMount(const char *app_path, const char *patch_path,
///     const char *rif_path, char *mount_point)
///
/// Mounts ANOTHER application's encrypted data decrypted. The library here holds no encrypted
/// application - an import decrypts it - so its files already read plainly at `ux0:app/`, and
/// there is no encrypted tree a mount could open.
pub(super) fn game_data_mount(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let path = ctx.arg(0);
    let path = if path == 0 { String::new() } else { ctx.read_cstr(path, 256) };
    tracing::warn!(target: "vitaslop::cb", path, "sceAppMgrGameDataMount refused: no encrypted application data here");
    ctx.ret(APPMGR_ERROR_INTERNAL);
}

/// int sceAppMgrUmount(const char *mount_point)
///
/// A homebrew unmounts `app0:` to reach its own folder writable at `ux0:app/<title id>/`. Both
/// spellings already work here at once, so that one succeeds; no other mount was ever made.
pub(super) fn umount(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let p = ctx.arg(0);
    let r = if p == 0 {
        APPMGR_ERROR_NULL_POINTER
    } else if ctx.read_cstr(p, 32).eq_ignore_ascii_case("app0:") {
        0
    } else {
        APPMGR_ERROR_PARAM
    };
    ctx.ret(r);
}

/// The memory card's size and free space as this console reports them: a 16 GB card, half full.
const CARD_BYTES: u64 = 16 << 30;
const CARD_FREE_BYTES: u64 = 8 << 30;

/// int sceAppMgrGetDevInfo(const char *dev, uint64_t *max_size, uint64_t *free_size)
///
/// The memory card (`ux0:`) is the one storage device present.
pub(super) fn get_dev_info(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let (dev, max, free) = (ctx.arg(0), ctx.arg(1), ctx.arg(2));
    if dev == 0 {
        ctx.ret(APPMGR_ERROR_NULL_POINTER);
        return;
    }
    if !ctx.read_cstr(dev, 16).trim_end_matches('/').eq_ignore_ascii_case("ux0:") {
        ctx.ret(APPMGR_ERROR_PARAM);
        return;
    }
    for (out, v) in [(max, CARD_BYTES), (free, CARD_FREE_BYTES)] {
        if out != 0 {
            ctx.write_bytes(out, &v.to_le_bytes());
        }
    }
    ctx.ret(0);
}

/// int sceShellUtilLock(SceShellUtilLockType type)
///
/// Stops the shell from acting on the PS button, the quick menu and so on while the
/// application runs. No shell runs over the application here, so the lock has nothing left to
/// stop; it is held because it is the caller's own state.
pub(super) fn shell_util_lock(ctx: &mut GuestCtx, st: &mut VitaState) {
    st.shell.locks |= ctx.arg(0);
    ctx.ret(0);
}

/// int sceShellUtilUnlock(SceShellUtilLockType type)
pub(super) fn shell_util_unlock(ctx: &mut GuestCtx, st: &mut VitaState) {
    st.shell.locks &= !ctx.arg(0);
    ctx.ret(0);
}

/// int scePromoterUtility{DeletePkg,PromotePkgWithRif}(...)
///
/// Install or delete an application. The library belongs to the front end and only the player
/// changes it, so both fail - a success would tell the caller a game was gone, or installed.
pub(super) fn promoter_refused(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let p = ctx.arg(0);
    let what = if p == 0 { String::new() } else { ctx.read_cstr(p, 256) };
    tracing::warn!(target: "vitaslop::cb", what, "package install/delete refused: the library is managed outside the guest");
    ctx.ret(KERNEL_ERROR_ERROR);
}

/// int sceRegMgrGetKeyInt(const char *category, const char *name, int *buf)
pub(super) fn reg_get_key_int(ctx: &mut GuestCtx, st: &mut VitaState) {
    let (cat, name, buf) = (ctx.arg(0), ctx.arg(1), ctx.arg(2));
    if cat == 0 || name == 0 || buf == 0 {
        ctx.ret(KERNEL_ERROR_ILLEGAL_ADDR);
        return;
    }
    let (cat, name) = (ctx.read_cstr(cat, 128), ctx.read_cstr(name, 64));
    match reg_int(&cat, &name) {
        Some(v) => {
            ctx.write_u32(buf, v);
            ctx.ret(0);
        }
        None => {
            st.note_unknown_key(&cat, &name);
            ctx.ret(KERNEL_ERROR_ERROR);
        }
    }
}

/// The integer registry keys this console has values for - the ones `sceAppUtilSystemParamGetInt`
/// reports, under their registry names, so the two routes to one setting agree.
fn reg_int(category: &str, name: &str) -> Option<u32> {
    match (category.trim_end_matches('/'), name) {
        ("/CONFIG/SYSTEM", "language") => Some(super::services::SCE_SYSTEM_PARAM_LANG_ENGLISH_US),
        ("/CONFIG/SYSTEM", "button_assign") => Some(super::services::SCE_SYSTEM_PARAM_ENTER_BUTTON_CROSS),
        // The volume buttons' level, 0 to 30. The guest's output is never attenuated here - the
        // host has its own volume - so the console's is all the way up.
        ("/CONFIG/SOUND", "main_volume") => Some(30),
        _ => None,
    }
}

/// int sceRegMgrGetKeyStr(const char *category, const char *name, char *buf, const int size)
pub(super) fn reg_get_key_str(ctx: &mut GuestCtx, st: &mut VitaState) {
    let (cat, name, buf, size) = (ctx.arg(0), ctx.arg(1), ctx.arg(2), ctx.arg(3) as usize);
    if cat == 0 || name == 0 || buf == 0 || size == 0 {
        ctx.ret(KERNEL_ERROR_ILLEGAL_ADDR);
        return;
    }
    let (cat, name) = (ctx.read_cstr(cat, 128), ctx.read_cstr(name, 64));
    if (cat.trim_end_matches('/'), name.as_str()) == ("/CONFIG/SYSTEM", "username") {
        let user = super::services::DEFAULT_USERNAME;
        let mut out = user[..user.len().min(size - 1)].to_vec();
        out.push(0);
        ctx.write_bytes(buf, &out);
        ctx.ret(0);
    } else {
        st.note_unknown_key(&cat, &name);
        ctx.ret(KERNEL_ERROR_ERROR);
    }
}

/// The system software this console reports: 3.65.
const SW_VERSION: u32 = 0x0365_0000;
const SW_VERSION_STRING: &[u8] = b"3.65";

/// int sceKernelGetSystemSwVersion(SceKernelSystemSwVersion *version)
///
/// `{ SceSize size; char versionString[0x1C]; SceUInt version; SceUInt unk_24; }`, 0x28 bytes.
/// `size` is the caller's and is left alone.
pub(super) fn get_system_sw_version(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let p = ctx.arg(0);
    if p == 0 {
        ctx.ret(KERNEL_ERROR_ILLEGAL_ADDR);
        return;
    }
    let mut s = [0u8; 0x1C];
    s[..SW_VERSION_STRING.len()].copy_from_slice(SW_VERSION_STRING);
    ctx.write_bytes(p + 4, &s);
    ctx.write_u32(p + 0x20, SW_VERSION);
    ctx.ret(0);
}

/// SceUID sceKernelLoadStartModule(const char *path, SceSize args, void *argp, int flags,
///     SceKernelLMOption *option, int *status)
///
/// Every module a title carries is linked before it runs, so nothing can be loaded afterwards.
/// The two failures are told apart because a caller treats them differently: a plugin that is
/// not installed is ordinary, one that is present and will not load is not.
pub(super) fn load_start_module(ctx: &mut GuestCtx, st: &mut VitaState) {
    let p = ctx.arg(0);
    if p == 0 {
        ctx.ret(KERNEL_ERROR_ILLEGAL_ADDR);
        return;
    }
    let path = ctx.read_cstr(p, 256);
    let present = st.io_size(&path).is_some();
    tracing::warn!(target: "vitaslop::cb", path, present, "sceKernelLoadStartModule refused: a module cannot be loaded into a running application");
    ctx.ret(if present { MODULEMGR_NOEXEC } else { MODULEMGR_NOENT });
}

/// int sceKernelStopUnloadModule(SceUID modid, ...) and `_vshKernelSearchModuleByName`: about
/// a module that was never loaded, since [`load_start_module`] loads none.
pub(super) fn no_such_module(ctx: &mut GuestCtx, _st: &mut VitaState) {
    ctx.ret(MODULEMGR_NO_MOD);
}

/// taiHEN's kernel-module calls. There is no guest kernel for a plugin to run in.
pub(super) fn tai_refused(ctx: &mut GuestCtx, _st: &mut VitaState) {
    tracing::warn!(target: "vitaslop::cb", "a taiHEN kernel-plugin call was refused: no kernel runs here");
    ctx.ret(TAI_ERROR_SYSTEM);
}

/// int scePowerRequestColdReset(void)
///
/// Reboot the console: the application ends and does not come back.
pub(super) fn cold_reset(_ctx: &mut GuestCtx, _st: &mut VitaState) -> SvcOutcome {
    tracing::warn!(target: "vitaslop::status", "the application restarted the console; the run ends here");
    SvcOutcome::Halt
}

/// int sceNetEtherNtostr(const SceNetEtherAddr *n, char *str, unsigned int len)
///
/// Six colon-separated hex octets and a NUL: 18 bytes, refused in a smaller buffer.
pub(super) fn net_ether_ntostr(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let (n, out, len) = (ctx.arg(0), ctx.arg(1), ctx.arg(2));
    if n == 0 || out == 0 || len < 18 {
        ctx.ret(super::services::SCE_NET_ERROR_EINVAL);
        return;
    }
    let mac = ctx.read_bytes(n, 6);
    let mut s = mac.iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(":").into_bytes();
    s.push(0);
    ctx.write_bytes(out, &s);
    ctx.ret(0);
}

// --- SceSqlite ---
//
// The databases a system application opens are the shell's (installed applications, trophies),
// and this memory card holds none. So every open FAILS, with SQLite's own code for it, and the
// rest of the API is what SQLite defines on a connection that never opened.

const SQLITE_OK: u32 = 0;
const SQLITE_CANTOPEN: u32 = 14;
const SQLITE_MISUSE: u32 = 21;

/// int sqlite3_open_v2(const char *filename, sqlite3 **ppDb, int flags, const char *zVfs)
///
/// A handle is written even though the open failed: SQLite documents that, and a caller closes
/// it either way.
pub(super) fn sqlite_open_v2(ctx: &mut GuestCtx, st: &mut VitaState) {
    let (name, out) = (ctx.arg(0), ctx.arg(1));
    if out == 0 {
        ctx.ret(SQLITE_MISUSE);
        return;
    }
    let path = if name == 0 { String::new() } else { ctx.read_cstr(name, 256) };
    let present = st.io_size(&path).is_some();
    tracing::warn!(target: "vitaslop::cb", path, present, "sqlite3_open_v2 refused: this console carries no SQLite databases");
    let handle = st.new_uid() as u32;
    st.shell.sqlite.insert(handle);
    ctx.write_u32(out, handle);
    ctx.ret(SQLITE_CANTOPEN);
}

/// int sqlite3_close(sqlite3 *) - a NULL handle is a documented no-op.
pub(super) fn sqlite_close(ctx: &mut GuestCtx, st: &mut VitaState) {
    let h = ctx.arg(0);
    ctx.ret(if h == 0 || st.shell.sqlite.remove(&h) { SQLITE_OK } else { SQLITE_MISUSE });
}

/// int sqlite3_prepare_v2(sqlite3 *db, const char *sql, int n, sqlite3_stmt **out, const char **tail)
pub(super) fn sqlite_prepare_v2(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let out = ctx.arg(3);
    if out != 0 {
        ctx.write_u32(out, 0);
    }
    ctx.ret(SQLITE_MISUSE);
}

/// int sqlite3_finalize(sqlite3_stmt *) - NULL, the only statement there is, is a no-op.
pub(super) fn sqlite_finalize(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let s = ctx.arg(0);
    ctx.ret(if s == 0 { SQLITE_OK } else { SQLITE_MISUSE });
}

/// int sqlite3_step / sqlite3_bind_text on a statement that was never prepared.
pub(super) fn sqlite_misuse(ctx: &mut GuestCtx, _st: &mut VitaState) {
    ctx.ret(SQLITE_MISUSE);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nid::services as nid;
    use crate::world::DeterministicWorld;

    struct OneFile;
    impl FileBacking for OneFile {
        fn len(&self, key: &str) -> Option<usize> {
            (key == "sce_sys/icon0.png").then_some(3)
        }
        fn read_at(&self, _key: &str, off: usize, buf: &mut [u8]) -> usize {
            let src = &b"png"[off.min(3)..];
            let n = src.len().min(buf.len());
            buf[..n].copy_from_slice(&src[..n]);
            n
        }
        fn keys(&self) -> Vec<String> {
            vec!["sce_sys/icon0.png".into()]
        }
    }

    fn state() -> VitaState {
        VitaState::new(0, 0x1000, Box::new(DeterministicWorld::default()))
    }

    /// Call `f` through the real dispatch with integer arguments; returns r0.
    fn call(st: &mut VitaState, mem: &mut [u8], f: u32, args: [u32; 4]) -> u32 {
        let mut regs = [0u32; 16];
        regs[..4].copy_from_slice(&args);
        let mut vfp = [0u32; crate::host::VFP_ARG_COUNT];
        let mut guest = crate::host::SliceMemory(mem);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut guest, 0);
        crate::vita::dispatch(0, f, &mut ctx, st);
        regs[0]
    }

    fn put(mem: &mut [u8], at: usize, s: &str) {
        mem[at..at + s.len()].copy_from_slice(s.as_bytes());
        mem[at + s.len()] = 0;
    }

    /// An installed application lists under `ux0:app/`, reads there, and a launch of it is
    /// accepted once and handed over only after the launcher ended or had its grace.
    #[test]
    fn an_installed_app_is_listed_read_and_launched() {
        let (mut st, mut mem) = (state(), vec![0u8; 0x1000]);
        st.add_installed_app("TEST00001", Box::new(OneFile));
        let names: Vec<String> = st.list_dir("ux0:app").into_iter().map(|e| e.name).collect();
        assert_eq!(names, ["TEST00001"]);
        assert_eq!(st.read_file("ux0:app/TEST00001/sce_sys/icon0.png").as_deref(), Some(&b"png"[..]));

        put(&mut mem, 0x100, "psgm:play?titleid=test00001&param=a%20b");
        assert_eq!(call(&mut st, &mut mem, nid::APPMGR_LAUNCH_APP_BY_URI, [0x20000, 0x100, 0, 0]), 0);
        assert_eq!(st.take_launch_request(LAUNCH_GRACE_FRAMES - 1, false), None, "still in its grace");
        let want = LaunchRequest { title_id: "TEST00001".into(), param: "param=a%20b".into() };
        assert_eq!(st.take_launch_request(1, true), Some(want));
        assert_eq!(st.take_launch_request(1000, true), None, "handed over once");
    }

    /// A launch of something not installed, or of a system application, is an error and starts
    /// nothing.
    #[test]
    fn a_launch_of_what_is_not_here_is_refused() {
        let (mut st, mut mem) = (state(), vec![0u8; 0x1000]);
        put(&mut mem, 0x100, "psgm:play?titleid=TEST00002");
        put(&mut mem, 0x200, "settings_dlg:");
        put(&mut mem, 0x300, "TEST00002");
        for (f, args) in [
            (nid::APPMGR_LAUNCH_APP_BY_URI, [0x20000, 0x100, 0, 0]),
            (nid::APPMGR_LAUNCH_APP_BY_URI, [0x20000, 0x200, 0, 0]),
            (nid::APPMGR_LAUNCH_APP_BY_NAME, [0x60000, 0x300, 0, 0]),
            (nid::APPMGR_LAUNCH_APP_BY_NAME2, [0x300, 0, 0, 0]),
        ] {
            assert_eq!(call(&mut st, &mut mem, f, args), APPMGR_ERROR_PARAM);
        }
        assert_eq!(st.take_launch_request(1000, true), None);
    }

    /// The registry and the system-parameter route report one language and one user name.
    #[test]
    fn the_registry_agrees_with_the_system_parameters() {
        let (mut st, mut mem) = (state(), vec![0u8; 0x1000]);
        put(&mut mem, 0x100, "/CONFIG/SYSTEM");
        put(&mut mem, 0x140, "language");
        put(&mut mem, 0x180, "username");
        put(&mut mem, 0x1c0, "no_such_key");
        assert_eq!(call(&mut st, &mut mem, nid::REG_MGR_GET_KEY_INT, [0x100, 0x140, 0x400, 0]), 0);
        assert_eq!(mem[0x400], super::super::services::SCE_SYSTEM_PARAM_LANG_ENGLISH_US as u8);
        assert_eq!(call(&mut st, &mut mem, nid::REG_MGR_GET_KEY_STR, [0x100, 0x180, 0x400, 4]), 0);
        assert_eq!(&mem[0x400..0x404], b"Pla\0", "truncated to the caller's buffer");
        assert_ne!(call(&mut st, &mut mem, nid::REG_MGR_GET_KEY_INT, [0x100, 0x1c0, 0x400, 0]), 0);
    }

    /// A database that is not here fails to open with SQLite's code, and the handle it still
    /// hands back closes exactly once.
    #[test]
    fn a_missing_database_cannot_be_opened() {
        let (mut st, mut mem) = (state(), vec![0u8; 0x1000]);
        put(&mut mem, 0x100, "ur0:shell/db/app.db");
        assert_eq!(call(&mut st, &mut mem, nid::SQLITE3_OPEN_V2, [0x100, 0x400, 1, 0]), SQLITE_CANTOPEN);
        let h = u32::from_le_bytes(mem[0x400..0x404].try_into().unwrap());
        assert_ne!(h, 0);
        assert_eq!(call(&mut st, &mut mem, nid::SQLITE3_CLOSE, [h, 0, 0, 0]), SQLITE_OK);
        assert_eq!(call(&mut st, &mut mem, nid::SQLITE3_CLOSE, [h, 0, 0, 0]), SQLITE_MISUSE);
    }

    #[test]
    fn a_mac_address_prints_as_six_octets() {
        let (mut st, mut mem) = (state(), vec![0u8; 0x1000]);
        mem[0x100..0x106].copy_from_slice(&[0, 0x1b, 2, 0xff, 4, 5]);
        assert_eq!(call(&mut st, &mut mem, nid::NET_ETHER_NTOSTR, [0x100, 0x200, 18, 0]), 0);
        assert_eq!(&mem[0x200..0x212], b"00:1b:02:ff:04:05\0");
        assert_ne!(call(&mut st, &mut mem, nid::NET_ETHER_NTOSTR, [0x100, 0x200, 17, 0]), 0);
    }
}
