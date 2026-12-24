//! NID constants and name resolution for the modules the cube uses. NIDs are
//! facts from the MIT vita-headers database. Grouped by module to mirror that
//! database and keep the handler files organized the same way.
//!
//! Dispatch matches on the function NID (globally unique), so a library-NID
//! mismatch cannot misroute a call; the library NID is carried only for logging.

/// Library NIDs (for logging and grouping).
pub mod lib {
    pub const SCE_GXM: u32 = 0xF76B_66BD;
    pub const SCE_DISPLAY_USER: u32 = 0x4FAA_CD11;
    pub const SCE_CTRL: u32 = 0xD197_E3C7;
    pub const SCE_SYSMEM: u32 = 0x37FE_725A;
    /// SceLibKernel: the user-facing libc/clib and process/thread wrappers
    /// (sceClib*, sceKernelExitProcess, sceKernelCreateThread, ...).
    pub const SCE_LIB_KERNEL: u32 = 0xCAE9_ACE6;
    /// SceThreadmgr: the thread-manager primitives (sceKernelDelayThread, ...).
    pub const SCE_THREADMGR: u32 = 0x859A_24B1;
    /// SceIofilemgr: the file IO library (sceIoRead/Write/Close/Lseek32). Note the
    /// user-facing sceIoOpen/Lseek/Getstat/Mkdir/Remove live under SceLibKernel;
    /// dispatch is by func NID, so the split is only cosmetic.
    pub const SCE_IO_FILEMGR: u32 = 0xF2FF_276E;
    /// SceNgsUser: the NGS software synthesizer (voices, racks, patches).
    pub const SCE_NGS: u32 = 0xB015_98D9;
    /// SceAudio: the low-level PCM audio-output ports (sceAudioOut*).
    pub const SCE_AUDIO: u32 = 0x438B_B957;
}

/// SceGxm function NIDs.
pub mod gxm {
    pub const INITIALIZE: u32 = 0xB0F1_E4EC;
    /// The "vsh" entry a system-mode homebrew uses: the same initialisation.
    pub const VSH_INITIALIZE: u32 = 0xA04F_5FAC;
    pub const TERMINATE: u32 = 0xB627_DE66;
    pub const MAP_MEMORY: u32 = 0xC61E_34FC;
    pub const MAP_VERTEX_USSE_MEMORY: u32 = 0xFA43_7510;
    pub const MAP_FRAGMENT_USSE_MEMORY: u32 = 0x0084_02C6;
    pub const CREATE_CONTEXT: u32 = 0xE84C_E5B4;
    pub const DESTROY_CONTEXT: u32 = 0xEDDC_5FB2;
    pub const CREATE_RENDER_TARGET: u32 = 0x207A_F96B;
    pub const DESTROY_RENDER_TARGET: u32 = 0x0B94_C50A;
    pub const COLOR_SURFACE_INIT: u32 = 0xED0F_6E25;
    /// `sceGxmColorSurfaceInitDisabled`: a colour surface that writes nothing, which is
    /// what a depth-only pass (a shadow map, a z-prepass) binds.
    pub const COLOR_SURFACE_INIT_DISABLED: u32 = 0x6136_39FA;
    pub const DEPTH_STENCIL_SURFACE_INIT: u32 = 0xCA9D_41D1;
    pub const DEPTH_STENCIL_SURFACE_INIT_DISABLED: u32 = 0xA41D_B0D6;
    pub const SYNC_OBJECT_CREATE: u32 = 0x6A60_13E1;
    pub const SYNC_OBJECT_DESTROY: u32 = 0x889A_E88C;
    pub const SHADER_PATCHER_CREATE: u32 = 0x0503_2658;
    pub const SHADER_PATCHER_DESTROY: u32 = 0xEAA5_B100;
    pub const PROGRAM_CHECK: u32 = 0xED8B_6C69;
    pub const SHADER_PATCHER_REGISTER_PROGRAM: u32 = 0x2B52_8462;
    pub const SHADER_PATCHER_UNREGISTER_PROGRAM: u32 = 0xF103_AF8A;
    /// The same teardown, with the patcher's "this program is still referenced" check
    /// skipped: a title that drops a whole shader set at once uses it so it need not
    /// release every derived program first. Nothing here reference-counts registrations,
    /// so it is exactly the unforced form.
    pub const SHADER_PATCHER_FORCE_UNREGISTER_PROGRAM: u32 = 0x630D_4B2E;
    /// The TRANSFER ENGINE: a fixed-function rectangle move with no scene and no shader.
    pub const TRANSFER_COPY: u32 = 0x6231_2BF8;
    pub const TRANSFER_DOWNSCALE: u32 = 0xD10F_7EAD;
    pub const SHADER_PATCHER_CREATE_VERTEX_PROGRAM: u32 = 0xB7BB_A6D5;
    pub const SHADER_PATCHER_CREATE_FRAGMENT_PROGRAM: u32 = 0x4ED2_E49D;
    pub const SHADER_PATCHER_RELEASE_VERTEX_PROGRAM: u32 = 0xAC1F_F2DA;
    /// The patcher's own reference counts, which a title reads to decide whether a
    /// program is still shared before releasing it. `psp2/gxm.h` publishes both.
    pub const SHADER_PATCHER_GET_VERTEX_PROGRAM_REF_COUNT: u32 = 0xA1A1_6FF6;
    pub const SHADER_PATCHER_GET_FRAGMENT_PROGRAM_REF_COUNT: u32 = 0x2C55_50F0;
    pub const SHADER_PATCHER_RELEASE_FRAGMENT_PROGRAM: u32 = 0xBE27_43D1;
    /// The `SceGxmProgram*` a patched program was created from.
    pub const VERTEX_PROGRAM_GET_PROGRAM: u32 = 0xBC52_320E;
    pub const FRAGMENT_PROGRAM_GET_PROGRAM: u32 = 0xE0E3_B3F8;
    pub const PROGRAM_FIND_PARAMETER_BY_NAME: u32 = 0x2777_94C4;
    pub const SHADER_PATCHER_GET_PROGRAM_FROM_ID: u32 = 0xA949_A803;
    pub const PROGRAM_PARAMETER_GET_RESOURCE_INDEX: u32 = 0x5C79_D59A;
    pub const PROGRAM_GET_PARAMETER_COUNT: u32 = 0xD5D5_FCCD;
    pub const PROGRAM_GET_PARAMETER: u32 = 0x06FF_9151;
    pub const PROGRAM_PARAMETER_GET_CATEGORY: u32 = 0x1997_DC17;
    pub const PROGRAM_PARAMETER_GET_TYPE: u32 = 0x7B90_23C3;
    pub const PROGRAM_PARAMETER_GET_COMPONENT_COUNT: u32 = 0xBD29_98D1;
    pub const PROGRAM_PARAMETER_GET_CONTAINER_INDEX: u32 = 0xBB58_267D;
    pub const PROGRAM_PARAMETER_GET_ARRAY_SIZE: u32 = 0xDBA8_D061;
    pub const PROGRAM_PARAMETER_GET_NAME: u32 = 0x6AF8_8A5D;
    pub const PROGRAM_PARAMETER_IS_REG_FORMAT: u32 = 0x871E_5009;
    pub const PROGRAM_PARAMETER_GET_INDEX: u32 = 0x6E61_DDF5;
    pub const BEGIN_SCENE: u32 = 0x8734_FF4E;
    pub const END_SCENE: u32 = 0xFE30_0E2F;
    pub const SET_VERTEX_PROGRAM: u32 = 0x31FF_8ABD;
    pub const SET_FRAGMENT_PROGRAM: u32 = 0xAD2F_48D9;
    pub const RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER: u32 = 0x9711_8913;
    pub const SET_UNIFORM_DATA_F: u32 = 0x65DD_0C84;
    pub const SET_VERTEX_STREAM: u32 = 0x895D_F2E9;
    pub const DRAW: u32 = 0xBC05_9AFC;
    pub const DRAW_INSTANCED: u32 = 0x14C4_E7D3;
    pub const PAD_HEARTBEAT: u32 = 0x3D25_FCE9;
    pub const DISPLAY_QUEUE_ADD_ENTRY: u32 = 0xEC5C_26B5;
    pub const DISPLAY_QUEUE_FINISH: u32 = 0xB98C_5B0D;
    pub const FINISH: u32 = 0x0733_D8AE;
    // Fragment textures.
    pub const SET_FRAGMENT_TEXTURE: u32 = 0x29C3_4DF5;
    pub const TEXTURE_INIT_LINEAR: u32 = 0x4811_AECB;
    pub const TEXTURE_INIT_LINEAR_STRIDED: u32 = 0x6679_BEF0;
    pub const TEXTURE_INIT_SWIZZLED: u32 = 0xD572_D547;
    pub const TEXTURE_INIT_SWIZZLED_ARBITRARY: u32 = 0x5DBF_BA2C;
    pub const TEXTURE_INIT_TILED: u32 = 0xE6F0_DB27;
    pub const TEXTURE_SET_DATA: u32 = 0x8558_14C4;
    pub const TEXTURE_SET_FORMAT: u32 = 0xFC94_3596;
    pub const TEXTURE_SET_MAG_FILTER: u32 = 0xFA69_5FD7;
    pub const TEXTURE_SET_MIN_FILTER: u32 = 0x4167_64E3;
    pub const TEXTURE_SET_MIP_FILTER: u32 = 0x1CA9_FE0B;
    pub const TEXTURE_SET_U_ADDR_MODE: u32 = 0x4281_763E;
    pub const TEXTURE_SET_V_ADDR_MODE: u32 = 0x126C_DAA3;
    pub const TEXTURE_GET_DATA: u32 = 0x5341_BD46;
    pub const TEXTURE_GET_WIDTH: u32 = 0x126A_3EB3;
    pub const TEXTURE_GET_HEIGHT: u32 = 0x5420_A086;
    pub const TEXTURE_GET_FORMAT: u32 = 0xE868_D2B3;
    pub const SET_FRAGMENT_UNIFORM_BUFFER: u32 = 0xEA0F_C310;
    pub const SET_VERTEX_UNIFORM_BUFFER: u32 = 0xC680_15E4;
    pub const RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER: u32 = 0x7B1F_ABB6;
    /// `sceGxmSet{Vertex,Fragment}DefaultUniformBuffer(context, bufferData)` - see
    /// `VitaState::set_default_uniform_buffer`.
    pub const SET_VERTEX_DEFAULT_UNIFORM_BUFFER: u32 = 0xC697_CAE5;
    pub const SET_FRAGMENT_DEFAULT_UNIFORM_BUFFER: u32 = 0xA824_EB24;
    // Fixed-function pipeline state setters (see `vita::gxm` render-state handlers).
    pub const SET_CULL_MODE: u32 = 0xE1CA_72AE;
    pub const SET_TWO_SIDED_ENABLE: u32 = 0x0DE9_AEB7;
    pub const SET_FRONT_DEPTH_FUNC: u32 = 0x14BD_831F;
    pub const SET_FRONT_DEPTH_BIAS: u32 = 0xAAA9_7F81;
    pub const SET_BACK_DEPTH_BIAS: u32 = 0x17B3_BF86;
    /// Named by the henkaku wiki's SceGxm export list and the dev wiki's VSH exports;
    /// prototypes from vita-headers `gxm.h`.
    pub const SET_W_CLAMP_ENABLE: u32 = 0x1BF8_B853;
    pub const SET_W_CLAMP_VALUE: u32 = 0xD096_336E;
    pub const SET_W_BUFFER_ENABLE: u32 = 0xEED8_6975;
    pub const SET_BACK_DEPTH_FUNC: u32 = 0xB042_A4D2;
    pub const SET_FRONT_DEPTH_WRITE_ENABLE: u32 = 0xF32C_BF34;
    pub const SET_FRONT_FRAGMENT_PROGRAM_ENABLE: u32 = 0x5759_58A8;
    pub const SET_BACK_FRAGMENT_PROGRAM_ENABLE: u32 = 0xE26B_4834;
    pub const SET_FRONT_POINT_LINE_WIDTH: u32 = 0x0675_2183;
    pub const SET_FRONT_POLYGON_MODE: u32 = 0xFD93_209D;
    pub const SET_FRONT_STENCIL_REF: u32 = 0x8FA6_FE44;
    pub const SET_FRONT_STENCIL_FUNC: u32 = 0xB864_5A9A;
    /// `sceGxmSetBackStencilFunc`: the two-sided counterpart, applied when
    /// `sceGxmSetTwoSidedEnable` is on. Recorded unconditionally - see `vita::gxm`.
    pub const SET_BACK_STENCIL_FUNC: u32 = 0x1A68_C8D2;
    pub const SET_VIEWPORT: u32 = 0x3EB3_380B;
    pub const SET_VIEWPORT_ENABLE: u32 = 0x814F_61EB;
    pub const SET_REGION_CLIP: u32 = 0x70C8_6868;
    // Surface / texture / parameter getters and sampler-state setters.
    pub const COLOR_SURFACE_GET_FORMAT: u32 = 0xF3C1_C6C6;
    pub const COLOR_SURFACE_GET_TYPE: u32 = 0x52FD_E962;
    pub const COLOR_SURFACE_SET_CLIP: u32 = 0x8645_6F7B;
    pub const COLOR_SURFACE_GET_CLIP: u32 = 0x07DF_EE4B;
    pub const COLOR_SURFACE_SET_FORMAT: u32 = 0x5F9A_3A16;
    pub const COLOR_SURFACE_GET_GAMMA_MODE: u32 = 0xEE0B_4DF0;
    pub const COLOR_SURFACE_SET_DITHER_MODE: u32 = 0x4502_7BAB;
    pub const COLOR_SURFACE_GET_DITHER_MODE: u32 = 0x200A_96E1;
    pub const TEXTURE_GET_TYPE: u32 = 0xF65D_4917;
    /// `_sceGxmProgramParameterGetSemantic` (the exported user variant).
    pub const PROGRAM_PARAMETER_GET_SEMANTIC: u32 = 0xAAFD_61D5;
    /// `sceGxmProgramParameterGetSemantic` - the public spelling, same signature.
    pub const PROGRAM_PARAMETER_GET_SEMANTIC_PUBLIC: u32 = 0xE6D9_C4CE;
    pub const PROGRAM_PARAMETER_GET_SEMANTIC_INDEX: u32 = 0xB85C_C13E;
    pub const TEXTURE_INIT_CUBE: u32 = 0x11DC_8DC9;
    pub const TEXTURE_SET_U_ADDR_MODE_SAFE: u32 = 0x8699_ECF4;
    pub const TEXTURE_SET_V_ADDR_MODE_SAFE: u32 = 0xFA22_F6CC;
    pub const TEXTURE_SET_LOD_BIAS: u32 = 0xB65E_E6F7;
    // Color-surface getters/setters beyond format.
    pub const COLOR_SURFACE_GET_DATA: u32 = 0x2DB6_026C;
    pub const COLOR_SURFACE_GET_STRIDE_IN_PIXELS: u32 = 0xF33D_9980;
    pub const COLOR_SURFACE_SET_GAMMA_MODE: u32 = 0xF5C8_9643;
    // Render-target sizing + GPU notification region.
    pub const GET_RENDER_TARGET_MEM_SIZE: u32 = 0xB291_C959;
    pub const GET_NOTIFICATION_REGION: u32 = 0x8BDE_825A;
    // Program reflection: default uniform-buffer size + fragment-program pass type.
    pub const PROGRAM_GET_DEFAULT_UNIFORM_BUFFER_SIZE: u32 = 0x8FA3_F9C3;
    pub const FRAGMENT_PROGRAM_GET_PASS_TYPE: u32 = 0xCE0B_0A76;
    // Texture getters (read back the sticky sampler/format state).
    pub const TEXTURE_GET_MIPMAP_COUNT_UNSAFE: u32 = 0x4CC4_2929;
    /// The checked variant of the above. GXM ships `Safe`/`Unsafe` pairs of several
    /// getters that differ only in whether the argument is validated, so both read the
    /// same field and share one handler here - but they are DIFFERENT NIDs, and a title
    /// linking the one we did not register gets a hard failure.
    pub const TEXTURE_GET_MIPMAP_COUNT: u32 = 0xF7B7_B1E4;
    pub const TEXTURE_GET_STRIDE: u32 = 0xB0BD_52F3;
    pub const TEXTURE_GET_LOD_BIAS: u32 = 0x2DE5_5DA5;
    pub const TEXTURE_GET_U_ADDR_MODE_SAFE: u32 = 0xC037_DA83;
    /// The unchecked spellings of the two getters above - same field, same answer.
    pub const TEXTURE_GET_U_ADDR_MODE: u32 = 0x2AE2_2788;
    pub const TEXTURE_GET_V_ADDR_MODE: u32 = 0x4613_6CA9;
    pub const TEXTURE_GET_MIP_FILTER: u32 = 0xCE94_CA15;
    pub const TEXTURE_GET_V_ADDR_MODE_SAFE: u32 = 0xD2F0_D9C1;
    pub const TEXTURE_GET_MAG_FILTER: u32 = 0xAE7F_BB51;
    pub const TEXTURE_GET_MIN_FILTER: u32 = 0x9206_66C6;
    pub const TEXTURE_GET_GAMMA_MODE: u32 = 0xF23F_CE81;
    pub const TEXTURE_SET_GAMMA_MODE: u32 = 0xA6D9_F4DA;
    // Precomputed draw family: bundle a vertex program + streams + draw params into a
    // guest-owned block, then replay it via sceGxmDrawPrecomputed.
    pub const GET_PRECOMPUTED_DRAW_SIZE: u32 = 0x41BB_D792;
    pub const PRECOMPUTED_DRAW_INIT: u32 = 0xA197_F096;
    pub const PRECOMPUTED_DRAW_SET_PARAMS: u32 = 0x884D_0D08;
    pub const PRECOMPUTED_DRAW_SET_VERTEX_STREAM: u32 = 0x6C93_6214;
    pub const DRAW_PRECOMPUTED: u32 = 0xED3F_78B8;
    // Precomputed vertex/fragment state: build (size/init/setters) + bind.
    pub const GET_PRECOMPUTED_VERTEX_STATE_SIZE: u32 = 0x9D83_CA3B;
    pub const GET_PRECOMPUTED_FRAGMENT_STATE_SIZE: u32 = 0x85DE_8506;
    pub const PRECOMPUTED_VERTEX_STATE_INIT: u32 = 0xBE93_7F8D;
    pub const PRECOMPUTED_FRAGMENT_STATE_INIT: u32 = 0xE297_D7AF;
    pub const PRECOMPUTED_VERTEX_STATE_SET_DEFAULT_UNIFORM_BUFFER: u32 = 0x34BF_64E3;
    pub const PRECOMPUTED_FRAGMENT_STATE_SET_DEFAULT_UNIFORM_BUFFER: u32 = 0x9123_6858;
    pub const PRECOMPUTED_VERTEX_STATE_GET_DEFAULT_UNIFORM_BUFFER: u32 = 0xBE5A_68EF;
    pub const PRECOMPUTED_FRAGMENT_STATE_GET_DEFAULT_UNIFORM_BUFFER: u32 = 0xCECB_584A;
    pub const PRECOMPUTED_VERTEX_STATE_SET_TEXTURE: u32 = 0x6A29_EB06;
    pub const PRECOMPUTED_FRAGMENT_STATE_SET_TEXTURE: u32 = 0x2911_8BF1;
    pub const SET_PRECOMPUTED_VERTEX_STATE: u32 = 0xB762_6A93;
    pub const SET_PRECOMPUTED_FRAGMENT_STATE: u32 = 0xF895_2750;
    // Depth/stencil surface: the whole struct layout is published (`SceGxmDepthStencilSurface`,
    // 0x14 bytes), so these setters write the real fields rather than a shadow.
    pub const DEPTH_STENCIL_SURFACE_SET_BACKGROUND_DEPTH: u32 = 0x32F2_80F0;
    pub const DEPTH_STENCIL_SURFACE_SET_BACKGROUND_STENCIL: u32 = 0xF5D3_F3E8;
    pub const DEPTH_STENCIL_SURFACE_SET_FORCE_LOAD_MODE: u32 = 0x0C44_ACD7;
    pub const DEPTH_STENCIL_SURFACE_SET_FORCE_STORE_MODE: u32 = 0x12AA_A7AF;
    // Back-face render state (the front-face counterparts are above).
    pub const SET_BACK_DEPTH_WRITE_ENABLE: u32 = 0xC18B_706B;
    pub const SET_BACK_POLYGON_MODE: u32 = 0xF66E_C6FE;
    // Occlusion queries.
    pub const SET_VISIBILITY_BUFFER: u32 = 0x7767_EC49;
    pub const SET_FRONT_VISIBILITY_TEST_ENABLE: u32 = 0x3045_9117;
    pub const SET_FRONT_VISIBILITY_TEST_INDEX: u32 = 0x1262_5C34;
    pub const SET_FRONT_VISIBILITY_TEST_OP: u32 = 0xD0E3_CD9A;
    /// The BACK-face twins of the three above - see `VitaState::back_visibility`.
    pub const SET_BACK_VISIBILITY_TEST_ENABLE: u32 = 0x17CF_46B9;
    pub const SET_BACK_VISIBILITY_TEST_INDEX: u32 = 0xAE78_86FE;
    pub const SET_BACK_VISIBILITY_TEST_OP: u32 = 0xC83F_0AB3;
    // Unmapping: the inverse of the three map calls.
    pub const UNMAP_MEMORY: u32 = 0x828C_68E8;
    pub const UNMAP_VERTEX_USSE_MEMORY: u32 = 0x0991_34F5;
    pub const UNMAP_FRAGMENT_USSE_MEMORY: u32 = 0x80CC_EDBB;
    // Colour surface: the scale mode `Init` takes, and a data-pointer rebind.
    pub const COLOR_SURFACE_GET_SCALE_MODE: u32 = 0x6E3F_A74D;
    pub const COLOR_SURFACE_SET_SCALE_MODE: u32 = 0x6B96_EDF7;
    pub const SET_YUV_PROFILE: u32 = 0xB329_17F0;
    pub const COLOR_SURFACE_SET_DATA: u32 = 0x537C_A400;
    // Reflection + render-target/notification.
    pub const PROGRAM_GET_TYPE: u32 = 0x04BB_3C59;
    pub const PROGRAM_GET_FRAGMENT_PROGRAM_INPUTS: u32 = 0xC692_4709;
    /// `sceGxmProgramGetSize`: the byte length the container header declares.
    pub const PROGRAM_GET_SIZE: u32 = 0xBF5E_2090;
    /// `sceGxmPrecomputedDrawSetParamsInstanced`: `SetParams` plus an index wrap, the
    /// same extra argument `sceGxmDrawInstanced` takes.
    pub const PRECOMPUTED_DRAW_SET_PARAMS_INSTANCED: u32 = 0x3A7B_1633;
    pub const PROGRAM_FIND_PARAMETER_BY_SEMANTIC: u32 = 0x7FFF_DD7A;
    /// `sceGxmProgramFindParameterBySemantic`: the public export of the same lookup.
    pub const PROGRAM_FIND_PARAMETER_BY_SEMANTIC_PUBLIC: u32 = 0x633C_AA54;
    pub const RENDER_TARGET_GET_DRIVER_MEM_BLOCK: u32 = 0x4955_3737;
    pub const NOTIFICATION_WAIT: u32 = 0x9F44_8E79;
    // Vertex-stage texture bind, cube-arbitrary init, paletted textures.
    pub const SET_VERTEX_TEXTURE: u32 = 0x16C9_D339;
    /// `sceGxmSetVertexTexture` under its PUBLIC NID (a football title imports this one;
    /// `_sceGxmSetVertexTexture` above is the underscored export). Same handler.
    pub const SET_VERTEX_TEXTURE_PUBLIC: u32 = 0x9EB4_380F;
    /// `sceGxmShaderPatcherGet{Buffer,VertexUsse,FragmentUsse}MemAllocated(patcher,
    /// unsigned int *out)`: how much of the patcher's pools is in use. This patcher
    /// allocates nothing from the guest's pools, so zero is its truthful answer.
    pub const SHADER_PATCHER_GET_BUFFER_MEM_ALLOCATED: u32 = 0xC694_D039;
    pub const SHADER_PATCHER_GET_VERTEX_USSE_MEM_ALLOCATED: u32 = 0x7D2F_83C1;
    pub const SHADER_PATCHER_GET_FRAGMENT_USSE_MEM_ALLOCATED: u32 = 0x3C9D_DB4A;
    /// `unsigned int sceGxmShaderPatcherGetHostMemAllocated(patcher)` - the RETURN value, not an
    /// out-param. This patcher never calls the guest's host-alloc callback, so 0 is exact.
    pub const SHADER_PATCHER_GET_HOST_MEM_ALLOCATED: u32 = 0x9DBB_C71C;
    /// `sceGxmTransferFinish(void)`: wait for every transfer-unit job. `sceGxmTransferCopy`
    /// / `Downscale` are NOT implemented (a call is a hard failure that names it), so there
    /// is never a job to wait for and 0 is exact.
    pub const TRANSFER_FINISH: u32 = 0x4522_9C39;
    pub const TEXTURE_INIT_CUBE_ARBITRARY: u32 = 0xE3DF_5E3B;
    pub const TEXTURE_SET_PALETTE: u32 = 0xDD6A_ABFA;
    pub const TEXTURE_GET_PALETTE: u32 = 0x0D18_9C30;
    // Precomputed: the whole-array setters and the non-default uniform-buffer slots.
    pub const PRECOMPUTED_DRAW_SET_ALL_VERTEX_STREAMS: u32 = 0xB6C6_F571;
    pub const PRECOMPUTED_FRAGMENT_STATE_SET_ALL_TEXTURES: u32 = 0xC383_DE39;
    pub const PRECOMPUTED_VERTEX_STATE_SET_ALL_TEXTURES: u32 = 0xC40C_9127;
    /// The old-SDK import NID of the same call.
    pub const PRECOMPUTED_VERTEX_STATE_SET_ALL_TEXTURES_16XX: u32 = 0x8FF6_8274;
    pub const PRECOMPUTED_FRAGMENT_STATE_SET_ALL_UNIFORM_BUFFERS: u32 = 0x5A78_3DC3;
    pub const PRECOMPUTED_FRAGMENT_STATE_SET_UNIFORM_BUFFER: u32 = 0xB452_F1FB;
    pub const PRECOMPUTED_VERTEX_STATE_SET_ALL_UNIFORM_BUFFERS: u32 = 0x0389_861D;
    pub const PRECOMPUTED_VERTEX_STATE_SET_UNIFORM_BUFFER: u32 = 0xDBF9_7ED6;
    /// The shader patcher's USER DATA slot: one opaque word GXM keeps beside the patcher
    /// on the title's behalf (typically its allocator's `this`). Published in `psp2/gxm.h`
    /// as a `(patcher, void *userData)` pair with the getter below.
    pub const SHADER_PATCHER_SET_USER_DATA: u32 = 0xF9B8_FCFD;
    pub const SHADER_PATCHER_GET_USER_DATA: u32 = 0x96A7_E6DD;
    /// `sceGxmWaitEvent`: block until the GPU has finished the work submitted before it.
    /// No published prototype - see `vita::gxm::wait_event` for what is and is not known.
    pub const WAIT_EVENT: u32 = 0x8BD9_4593;
    /// The two-sided counterpart of [`SET_FRONT_STENCIL_REF`], applied when
    /// `sceGxmSetTwoSidedEnable` is on.
    pub const SET_BACK_STENCIL_REF: u32 = 0x866A_0517;
    /// `sceGxmProgramIsFragColorUsed`: whether a fragment program READS the frame buffer
    /// it is writing (programmable blending). Answered from the program itself - see
    /// `vita::gxm::program_is_frag_color_used`.
    pub const PROGRAM_IS_FRAG_COLOR_USED: u32 = 0x104F_23F4;
    /// `sceGxmProgramIsDiscardUsed` - see `vita::gxm::program_is_discard_used`.
    pub const PROGRAM_IS_DISCARD_USED: u32 = 0x029B_4F1C;
    /// `sceGxmProgramIsDepthReplaceUsed` - see `vita::gxm::program_is_depth_replace_used`.
    pub const PROGRAM_IS_DEPTH_REPLACE_USED: u32 = 0x8961_3EF2;
    /// The texture's minimum mip LEVEL, which unlike every other sampler field is split
    /// across control words 2 and 3 (`psp2/gxm.h`'s `lod_min0`/`lod_min1`).
    pub const TEXTURE_SET_LOD_MIN: u32 = 0xB79E_43DD;
    pub const TEXTURE_GET_LOD_MIN: u32 = 0xBE52_4A2C;
    /// The setter half of [`TEXTURE_GET_MIPMAP_COUNT`]'s field.
    pub const TEXTURE_SET_MIPMAP_COUNT: u32 = 0xD2DC_4643;
    pub const TEXTURE_SET_STRIDE: u32 = 0x58D0_EB0A;
    pub const TEXTURE_SET_WIDTH: u32 = 0x2EA1_78BE;
    pub const TEXTURE_SET_HEIGHT: u32 = 0xAEE7_FDD1;
    /// The underscore-prefixed exports of the same two setters.
    pub const TEXTURE_SET_WIDTH_INTERNAL: u32 = 0x5A69_0B60;
    pub const TEXTURE_SET_HEIGHT_INTERNAL: u32 = 0x1B20_D5DF;
    pub const TEXTURE_GET_NORMALIZE_MODE: u32 = 0x512B_B86C;
    pub const TEXTURE_SET_NORMALIZE_MODE: u32 = 0xCE8D_DAD0;
    pub const TEXTURE_VALIDATE: u32 = 0x5331_BED3;
    pub const DEPTH_STENCIL_SURFACE_GET_BACKGROUND_DEPTH: u32 = 0x269B_56BE;
    pub const DEPTH_STENCIL_SURFACE_GET_BACKGROUND_MASK: u32 = 0x85D4_DEFE;
    pub const DEPTH_STENCIL_SURFACE_GET_BACKGROUND_STENCIL: u32 = 0xAAFC_062B;
    pub const DEPTH_STENCIL_SURFACE_GET_FORCE_LOAD_MODE: u32 = 0x2F5C_C20C;
    pub const DEPTH_STENCIL_SURFACE_GET_FORCE_STORE_MODE: u32 = 0x544A_A05A;
    pub const DEPTH_STENCIL_SURFACE_GET_FORMAT: u32 = 0x8504_038D;
    pub const DEPTH_STENCIL_SURFACE_GET_STRIDE_IN_SAMPLES: u32 = 0x1162_8789;
    pub const DEPTH_STENCIL_SURFACE_IS_ENABLED: u32 = 0x0822_00E1;
    pub const DEPTH_STENCIL_SURFACE_SET_BACKGROUND_MASK: u32 = 0xF28A_688A;
    pub const PROGRAM_PARAMETER_IS_SAMPLER_CUBE: u32 = 0xF7AA_978B;
    pub const CREATE_DEFERRED_CONTEXT: u32 = 0x249D_5B00;
    pub const DESTROY_DEFERRED_CONTEXT: u32 = 0xD6A2_FF2F;
    pub const BEGIN_COMMAND_LIST: u32 = 0x944D_3F83;
    pub const END_COMMAND_LIST: u32 = 0x36D8_5916;
    pub const EXECUTE_COMMAND_LIST: u32 = 0xE8E1_39DD;
    pub const SET_DEFERRED_CONTEXT_VDM_BUFFER: u32 = 0x0B9D_13CE;
    pub const SET_DEFERRED_CONTEXT_VERTEX_BUFFER: u32 = 0x27CA_D127;
    pub const SET_DEFERRED_CONTEXT_FRAGMENT_BUFFER: u32 = 0xC6B3_FCD0;
    pub const GET_DEFERRED_CONTEXT_VDM_BUFFER: u32 = 0xAD8C_2EBA;
    pub const GET_DEFERRED_CONTEXT_VERTEX_BUFFER: u32 = 0x8763_2B9C;
    pub const GET_DEFERRED_CONTEXT_FRAGMENT_BUFFER: u32 = 0xFA08_1D05;
    pub const PUSH_USER_MARKER: u32 = 0x3276_C475;
    pub const POP_USER_MARKER: u32 = 0x4FA0_73A6;
    pub const SET_USER_MARKER: u32 = 0xC7A8_CB77;
    /// `sceGxmBeginSceneEx`: `sceGxmBeginScene` with the depth/stencil surface split into
    /// the one the scene LOADS from and the one it STORES to - see `vita::gxm::begin_scene_ex`.
    pub const BEGIN_SCENE_EX: u32 = 0x4709_CF5A;
    /// `sceGxmMidSceneFlush` - see `vita::gxm::mid_scene_flush`.
    pub const MID_SCENE_FLUSH: u32 = 0x2B5C_0444;
    /// `sceGxmTransferFill` - see `vita::gxm::transfer_fill`.
    pub const TRANSFER_FILL: u32 = 0x69DD_FF5E;
    /// `sceGxmProgramIsNativeColorUsed` - see `vita::gxm::program_is_native_color_used`.
    pub const PROGRAM_IS_NATIVE_COLOR_USED: u32 = 0xA429_7E57;
}

/// SceDisplayUser / SceDisplay function NIDs. `SET_FRAME_BUF` is SceDisplayUser
/// (lib 0x4FAACD11); `WAIT_VBLANK_START_MULTI` is SceDisplay (lib 0x5ED8F994).
/// Dispatch is by func NID, so the two libraries are grouped by concept here.
pub mod display {
    pub const SET_FRAME_BUF: u32 = 0x7A41_0B64;
    pub const WAIT_VBLANK_START_MULTI: u32 = 0xDD0A_13B8;
    pub const WAIT_VBLANK_START: u32 = 0x5795_E898;
    /// `sceDisplayWaitSetFrameBuf` (SceDisplay, lib 0x5ED8F994): block until the
    /// frame buffer queued by `sceDisplaySetFrameBuf` has been latched at vblank.
    pub const WAIT_SET_FRAME_BUF: u32 = 0x9423_560C;
    pub const REGISTER_VBLANK_START_CALLBACK: u32 = 0x6BDF_4C4D;
    pub const UNREGISTER_VBLANK_START_CALLBACK: u32 = 0x9843_6A80;
    /// The `...Multi` and `...CB` spellings of the two waits above. `Multi` takes a vblank
    /// COUNT; `CB` additionally runs the calling thread's pending callbacks while it waits.
    /// Separate NIDs, so a title that links only one of them must not hard-fail on it.
    pub const WAIT_SET_FRAME_BUF_MULTI: u32 = 0x7D98_64A8;
    pub const WAIT_SET_FRAME_BUF_CB: u32 = 0x814C_90AF;
    pub const WAIT_SET_FRAME_BUF_MULTI_CB: u32 = 0x3E79_6EF5;
    pub const WAIT_VBLANK_START_CB: u32 = 0x78B4_1B92;
    pub const WAIT_VBLANK_START_MULTI_CB: u32 = 0x05F2_7764;
    pub const GET_VCOUNT: u32 = 0xB6FD_E0BA;
    pub const GET_REFRESH_RATE: u32 = 0xA08C_A60D;
    /// `sceDisplayGetFrameBuf`: read back the framebuffer parameters the last
    /// [`SET_FRAME_BUF`] declared (SceDisplayUser, lib 0x4FAACD11).
    pub const GET_FRAME_BUF: u32 = 0x42AE_6BBC;
}

/// SceCtrl function NIDs.
pub mod ctrl {
    pub const PEEK_BUFFER_POSITIVE: u32 = 0xA9C3_CED6;
    /// `sceCtrlPeekBufferPositive2`: the same call in the API that also reports the extra
    /// buttons of an external (PS TV) controller - the built-in pad has none of them.
    pub const PEEK_BUFFER_POSITIVE2: u32 = 0x15F8_1E8C;
    pub const READ_BUFFER_POSITIVE: u32 = 0x67E7_AB83;
    pub const PEEK_BUFFER_NEGATIVE: u32 = 0x104E_D1A7;
    pub const READ_BUFFER_NEGATIVE: u32 = 0x15F9_6FB0;
    pub const SET_SAMPLING_MODE: u32 = 0xA497_B150;
    pub const SET_SAMPLING_MODE_EXT: u32 = 0xB1DC_4378;
    pub const GET_SAMPLING_MODE: u32 = 0xEC75_2AAF;
    pub const GET_SAMPLING_MODE_EXT: u32 = 0xBD27_F830;
    /// The rest of the sample calls: `Ext` (presses a dialog intercepted - none here) and the
    /// `2` spellings (shoulders as L1/R1). See `vita::ctrl::shoulders_as_l1_r1`.
    pub const PEEK_BUFFER_POSITIVE_EXT: u32 = 0xA594_54D3;
    pub const PEEK_BUFFER_POSITIVE_EXT2: u32 = 0x860B_F292;
    pub const PEEK_BUFFER_NEGATIVE2: u32 = 0x81A8_9660;
    pub const READ_BUFFER_POSITIVE2: u32 = 0xC422_6A3E;
    pub const READ_BUFFER_POSITIVE_EXT: u32 = 0xE2D9_9296;
    pub const READ_BUFFER_POSITIVE_EXT2: u32 = 0xA717_8860;
    pub const READ_BUFFER_NEGATIVE2: u32 = 0x27A0_C5FB;
}

/// SceSysmem (kernel memory) function NIDs.
pub mod sysmem {
    pub const ALLOC_MEM_BLOCK: u32 = 0xB9D5_EBDE;
    pub const GET_MEM_BLOCK_BASE: u32 = 0xB8EF_5818;
    pub const FREE_MEM_BLOCK: u32 = 0xA91E_15EE;
    /// SceDebugLed's user-mode export, declared in the same module as the kernel's
    /// `ksceKernelSetGPO` and sharing its NID.
    pub const SET_GPO: u32 = 0x78E7_02D3;
    /// Resolve an address back to the memory block that contains it.
    pub const FIND_MEM_BLOCK_BY_ADDR: u32 = 0xA33B_99D1;
    /// ...and describe that block (base, size, cacheability, access, type).
    pub const GET_MEM_BLOCK_INFO_BY_ADDR: u32 = 0x4010_AD65;
    pub const GET_MEM_BLOCK_INFO_BY_RANGE: u32 = 0x006F_3DB4;
    pub const GET_MODEL: u32 = 0xD0D4_F729;
    pub const GET_MODEL_FOR_CDIALOG: u32 = 0xA2CB_322F;
    pub const IS_PS_VITA_TV: u32 = 0x1453_A5E5;
    /// `sceKernelGetFreeMemorySize`: what is left in each user partition.
    pub const GET_FREE_MEMORY_SIZE: u32 = 0x87CC_580B;
    /// The JIT interface: a block meant for code the process generates, and the calls that
    /// switch it between writable and executable and flush it.
    pub const ALLOC_MEM_BLOCK_FOR_VM: u32 = 0xE2D7_E137;
    pub const OPEN_VM_DOMAIN: u32 = 0x9CA3_EB2B;
    pub const CLOSE_VM_DOMAIN: u32 = 0xD6CA_56CA;
    pub const SYNC_VM_DOMAIN: u32 = 0x19D2_A81A;
}

/// SceLibKernel function NIDs: the user-facing clib (string/memory/print) and the
/// process/thread wrappers. NIDs are facts from the MIT vita-headers database.
pub mod libkernel {
    // clib print family.
    pub const CLIB_PRINTF: u32 = 0xFA26_BC62;
    pub const CLIB_VPRINTF: u32 = 0x5EA3_B6CE;
    pub const CLIB_SNPRINTF: u32 = 0x8CBA_03D5;
    pub const CLIB_VSNPRINTF: u32 = 0xFA6B_E467;
    // clib memory/string family (pure, everything uses them).
    pub const CLIB_MEMCPY: u32 = 0x14E9_DBD7;
    /// `sceClibMemcpy_safe`: memcpy that tolerates overlapping ranges.
    pub const CLIB_MEMCPY_SAFE: u32 = 0x2E3B_02A1;
    /// `__stack_chk_fail`: a stack-protector canary check failed - the guest smashed a frame.
    pub const STACK_CHK_FAIL: u32 = 0x3769_1BF8;
    pub const CLIB_MEMMOVE: u32 = 0x7367_53C8;
    pub const CLIB_MEMSET: u32 = 0x6329_80D7;
    pub const CLIB_MEMCMP: u32 = 0x9CC2_BFDF;
    pub const CLIB_STRNLEN: u32 = 0xAC59_5E68;
    pub const CLIB_STRNCPY: u32 = 0xC458_D60A;
    pub const CLIB_STRNCMP: u32 = 0x660D_1F6D;
    pub const CLIB_STRCMP: u32 = 0xA2FB_4D9D;
    pub const CLIB_STRRCHR: u32 = 0x6E72_8AAE;
    pub const CLIB_STRNCASECMP: u32 = 0xB54C_0BE4;
    // clib memory spaces: a general allocator over a block of the title's own memory.
    pub const CLIB_MSPACE_CREATE: u32 = 0x3B9E_301A;
    pub const CLIB_MSPACE_DESTROY: u32 = 0xAE1A_21EC;
    pub const CLIB_MSPACE_MALLOC: u32 = 0x86EF_7680;
    pub const CLIB_MSPACE_FREE: u32 = 0x9C56_B4D1;
    pub const CLIB_MSPACE_MEMALIGN: u32 = 0x3C84_7D57;
    // Thread-local storage: a per-thread pointer slot indexed by key.
    pub const GET_TLS_ADDR: u32 = 0xB295_EB61;
    /// `sceKernelGetEventFlagInfo`: an event flag's attributes and current pattern.
    pub const GET_EVENT_FLAG_INFO: u32 = 0x8BA4_C0C1;
    // Message pipes: a byte FIFO between threads.
    pub const CREATE_MSG_PIPE: u32 = 0x0A10_C1C8;
    pub const SEND_MSG_PIPE: u32 = 0x0CA7_1EA2;
    pub const RECEIVE_MSG_PIPE: u32 = 0x4E81_DD5C;
    pub const TRY_SEND_MSG_PIPE: u32 = 0xDFC6_70E0;
    pub const TRY_RECEIVE_MSG_PIPE: u32 = 0x5615_B006;
    pub const GET_THREAD_TLS_ADDR: u32 = 0xBACA_6891;
    pub const GET_RANDOM_NUMBER: u32 = 0xB270_0165;
    // Process/thread timing and status.
    pub const GET_PROCESS_TIME: u32 = 0x4C46_72BF;
    pub const GET_PROCESS_TIME_WIDE: u32 = 0xB110_C123;
    pub const GET_THREAD_EXIT_STATUS: u32 = 0xD5DC_26C4;
    // process control.
    pub const EXIT_PROCESS: u32 = 0x7595_D9AA;
    // thread wrappers (user-facing; the ThreadMgr primitives back them).
    pub const CREATE_THREAD: u32 = 0xC5C1_1EE7;
    pub const START_THREAD: u32 = 0xF08D_E149;
    pub const WAIT_THREAD_END: u32 = 0xDDB3_95A9;
    pub const GET_THREAD_ID: u32 = 0x0FB9_72F9;
    /// An unnamed SceLibKernel export the title imports (present in no vita-headers
    /// revision, any firmware). Serviced as a clib no-op success (return 0) so the
    /// call is handled rather than left as an unimplemented gap.
    pub const UNKNOWN_023EAA62: u32 = 0x023E_AA62;
    // Thread and semaphore introspection.
    pub const GET_THREAD_INFO: u32 = 0x8D9C_5461;
    pub const GET_SEMA_INFO: u32 = 0x595D_3FA6;
    pub const GET_MUTEX_INFO: u32 = 0x9A6C_43CA;
    // Per-thread signals (sceKernelSendSignal's counterpart).
    pub const WAIT_SIGNAL: u32 = 0xADCA_94E5;
    // Callback-processing variants of the blocking waits. Same wait, plus a point at
    // which the kernel delivers pending callbacks to the calling thread.
    pub const WAIT_SEMA_CB: u32 = 0x1746_92B4;
    pub const WAIT_THREAD_END_CB: u32 = 0xC549_41ED;
    // Process/module queries.
    pub const GET_PROCESS_TIME_LOW: u32 = 0xE9F9_73B1;
    pub const GET_OPEN_PS_ID: u32 = 0x261E_2C34;
    pub const GET_MODULE_INFO_BY_ADDR: u32 = 0xD11A_5103;
    pub const CALL_MODULE_EXIT: u32 = 0x15E2_A45D;
    /// The ARM EABI divide-by-zero hooks. Both return their argument unchanged.
    pub const AEABI_IDIV0: u32 = 0x4373_B548;
    pub const AEABI_LDIV0: u32 = 0xFB23_5848;
    // File operations SceLibKernel re-exports on top of SceIofilemgr.
    pub const IO_CHSTAT: u32 = 0x2948_2F7F;
    pub const IO_DEVCTL: u32 = 0x04B3_0CB2;
    pub const IO_IOCTL: u32 = 0x54AB_ACFA;
    pub const IO_RENAME: u32 = 0xF737_E369;
    pub const IO_RMDIR: u32 = 0xE9F9_1EC8;
    pub const IO_SYNC: u32 = 0x98AC_ED6D;
    /// `sceKernelGetRWLockInfo`: a reader/writer lock's attributes and live holders.
    pub const GET_RW_LOCK_INFO: u32 = 0x079A_573B;
    /// `sceKernelBacktraceSelf`: walk the calling thread's own stack.
    pub const BACKTRACE_SELF: u32 = 0xD16C_03B0;
    /// `sceKernelCancelMsgPipe`: release every thread waiting on a message pipe.
    pub const CANCEL_MSG_PIPE: u32 = 0xEF14_BA37;
}

/// SceFios2Kernel: the kernel-side path OVERLAY layer beneath FIOS2. Titles ship
/// FIOS2's user half in their own package, so these are the floor that shipped
/// library stands on. See `vita::fios2`.
pub mod fios2 {
    pub const OVERLAY_ADD: u32 = 0x6DBC_F0B2;
    pub const OVERLAY_ADD_FOR_PROCESS: u32 = 0x2A38_1357;
    pub const OVERLAY_MODIFY: u32 = 0x6D6C_DE05;
    pub const OVERLAY_MODIFY_FOR_PROCESS: u32 = 0x6DF2_FC05;
    pub const OVERLAY_REMOVE: u32 = 0xB492_7173;
    pub const OVERLAY_REMOVE_FOR_PROCESS: u32 = 0xF827_7E07;
    pub const OVERLAY_GET_INFO: u32 = 0xF44F_3505;
    pub const OVERLAY_GET_INFO_FOR_PROCESS: u32 = 0xBC6B_3CC5;
    pub const OVERLAY_GET_LIST: u32 = 0x9379_E2D5;
    pub const OVERLAY_RESOLVE_SYNC: u32 = 0xE9AE_60FB;
    pub const OVERLAY_RESOLVE_WITH_RANGE_SYNC: u32 = 0x8CCA_471A;
    pub const OVERLAY_GET_RECOMMENDED_SCHEDULER: u32 = 0xB02E_0B26;
    pub const OVERLAY_THREAD_IS_DISABLED: u32 = 0x629F_4FE4;
    pub const OVERLAY_THREAD_SET_DISABLED: u32 = 0x3E91_72EA;
    pub const DH_OPEN_SYNC: u32 = 0x5D6A_1CCE;
    pub const DH_READ_SYNC: u32 = 0x2F06_ADC6;
    pub const DH_STAT_SYNC: u32 = 0x759E_BEE6;
    pub const DH_CHSTAT_SYNC: u32 = 0xF6A3_E335;
    pub const DH_SYNC_SYNC: u32 = 0x2A97_24C9;
    pub const DH_CLOSE_SYNC: u32 = 0x021B_4AF7;
}

/// SceFiber: cooperative user-level threads on guest-supplied stacks. See
/// [`crate::vita::fiber`] for the model and for the two calls whose prototypes are
/// unpublished.
pub mod fiber {
    pub const INITIALIZE_IMPL: u32 = 0xF24A_298C;
    pub const INITIALIZE_WITH_INTERNAL_OPTION_IMPL: u32 = 0xC6A3_F9BB;
    pub const ATTACH_CONTEXT_AND_SWITCH: u32 = 0xE00B_9AFE;
    pub const FINALIZE: u32 = 0xE160_F844;
    pub const GET_INFO: u32 = 0x1895_99B4;
    pub const GET_SELF: u32 = 0x414D_8CA5;
    pub const RETURN_TO_THREAD: u32 = 0x3B42_921F;
    pub const RUN: u32 = 0x7DF2_3243;
    pub const SWITCH: u32 = 0xE428_3144;
}

/// SceNet: the BSD-sockets surface, modelled OFFLINE (see [`crate::vita::net`]).
pub mod net {
    pub const SOCKET: u32 = 0xF084_FCE3;
    pub const SOCKET_CLOSE: u32 = 0x2982_2B4D;
    pub const BIND: u32 = 0x1296_A94B;
    pub const LISTEN: u32 = 0x7A8D_A094;
    pub const ACCEPT: u32 = 0x1ADF_9BB1;
    pub const CONNECT: u32 = 0x11E5_B6F6;
    pub const SEND: u32 = 0xE3DD_8CD9;
    pub const SENDTO: u32 = 0x52DB_31D5;
    pub const SENDMSG: u32 = 0x99C5_79AE;
    pub const RECV: u32 = 0x0236_43B7;
    pub const RECVFROM: u32 = 0xB226_138B;
    pub const SHUTDOWN: u32 = 0x69E5_0BB5;
    pub const GETSOCKNAME: u32 = 0x1C66_A6DB;
    pub const GETPEERNAME: u32 = 0x2348_D353;
    pub const SETSOCKOPT: u32 = 0x0655_05CA;
    pub const GETSOCKOPT: u32 = 0xBA65_2062;
    pub const GET_SOCK_INFO: u32 = 0xB1AF_6840;
    pub const SHOW_NETSTAT: u32 = 0x338E_DC2E;
    pub const HTONL: u32 = 0x4C30_B03C;
    pub const NTOHL: u32 = 0xD2EA_A645;
    pub const HTONS: u32 = 0x9FA3_207B;
    pub const NTOHS: u32 = 0x0784_5128;
    pub const INET_PTON: u32 = 0xD5EE_B048;
    pub const INET_NTOP: u32 = 0x9883_9B74;
    pub const ERRNO_LOC: u32 = 0xE37F_34AA;
    pub const RESOLVER_CREATE: u32 = 0x6DA2_9319;
    pub const RESOLVER_DESTROY: u32 = 0x3559_F098;
    pub const RESOLVER_START_NTOA: u32 = 0x1EB1_1857;
    pub const RESOLVER_START_ATON: u32 = 0x0424_AE26;
    pub const RESOLVER_GET_ERROR: u32 = 0x874E_F500;
    pub const RESOLVER_ABORT: u32 = 0x38EB_BD57;
    pub const EPOLL_CREATE: u32 = 0xF9D1_02AE;
    pub const EPOLL_DESTROY: u32 = 0x7915_CAF3;
    pub const EPOLL_CONTROL: u32 = 0x4C87_64AC;
    pub const EPOLL_WAIT: u32 = 0x45CE_337D;
    pub const EPOLL_ABORT: u32 = 0x93FC_C4E8;
    /// `sceNetEpollWaitCB`: the same wait, at which the kernel also delivers the calling
    /// thread's pending callbacks. A separate NID, so a title linking only this one must
    /// not hard-fail; it shares [`EPOLL_WAIT`]'s handler (see `vita::net`).
    pub const EPOLL_WAIT_CB: u32 = 0x92D3_E767;
    /// `sceNetSocketAbort`: unblock whatever is waiting on a socket, so a worker parked
    /// in a receive can be torn down.
    pub const SOCKET_ABORT: u32 = 0x891C_1B9B;
    /// `sceNetGetStatisticsInfo`: the stack's memory and packet counters.
    pub const GET_STATISTICS_INFO: u32 = 0xA86F_8FE5;
    /// `sceNetShowIfconfig` / `sceNetShowRoute`: print the interface and route tables to the
    /// debug console, as [`SHOW_NETSTAT`] prints the socket table.
    pub const SHOW_IFCONFIG: u32 = 0x658B_903B;
    pub const SHOW_ROUTE: u32 = 0x6AB3_B74B;
}

/// SceLibRudp (`0x3291_0D11`): reliable UDP over SceNet, modelled OFFLINE beside it (see
/// `vita::net`). Every value is from `vita-headers/db/360/SceLibRudp.yml`.
pub mod rudp {
    pub const INIT: u32 = 0x22C9_AA29;
    pub const END: u32 = 0x3EA0_961E;
    pub const ENABLE_INTERNAL_IO_THREAD: u32 = 0x3A49_5E69;
    pub const SET_EVENT_HANDLER: u32 = 0x396A_24D6;
    pub const SET_OPTION: u32 = 0xBD87_A5CA;
    pub const GET_OPTION: u32 = 0xE680_05E3;
    pub const CREATE_CONTEXT: u32 = 0x772C_07E8;
    pub const BIND: u32 = 0x8B76_6108;
    pub const INITIATE: u32 = 0x46B6_35BD;
    pub const ACTIVATE: u32 = 0xF115_1D91;
    pub const TERMINATE: u32 = 0x552B_2D3E;
    pub const GET_CONTEXT_STATUS: u32 = 0xD620_B557;
    pub const GET_STATUS: u32 = 0xD779_28C5;
    pub const GET_SIZE_READABLE: u32 = 0x6B74_CA22;
    pub const GET_SIZE_WRITABLE: u32 = 0xADE1_96DC;
    pub const READ: u32 = 0x30A9_438E;
    pub const WRITE: u32 = 0x69C9_DE15;
    pub const FLUSH: u32 = 0x8D45_BA52;
    pub const PROCESS_EVENTS: u32 = 0x24E3_6E39;
    pub const NET_RECEIVED: u32 = 0x2C1E_736E;
    pub const POLL_CREATE: u32 = 0x943D_96EC;
    pub const POLL_DESTROY: u32 = 0xC9AC_BDF0;
    pub const POLL_CONTROL: u32 = 0x1866_8BD8;
    pub const POLL_WAIT: u32 = 0x5591_8C7C;
}

/// SceNpPartyGameUtil (`0xB3B3_4742`): the system party a title can read its members from.
/// Every value is from the vita-headers NID database.
pub mod np_party {
    pub const INIT: u32 = 0xB304_962C;
    pub const TERM: u32 = 0xF524_AD2B;
    pub const REGISTER_HANDLER: u32 = 0x324C_76F0;
    pub const CHECK_CALLBACK: u32 = 0xB613_2502;
    pub const GET_STATE: u32 = 0x9F99_ADF7;
    pub const GET_MEMBERS: u32 = 0x420C_30E9;
    pub const GET_MEMBER_INFO: u32 = 0x0560_D9A1;
    pub const GET_MEMBER_VOICE_INFO: u32 = 0xFB20_0A6D;
}

/// SceHttp: the HTTP client surface, modelled OFFLINE (see [`crate::vita::http`]).
/// Every value here is from `vita-headers/db/360/SceLibHttp.yml`, library `SceHttp`
/// (`0xE8F1_5CDE`).
pub mod http {
    pub const CREATE_TEMPLATE: u32 = 0x6224_1DAB;
    pub const DELETE_TEMPLATE: u32 = 0xEC85_ECFB;
    pub const CREATE_CONNECTION_WITH_URL: u32 = 0xC616_C200;
    pub const CREATE_CONNECTION: u32 = 0xAEB3_307E;
    pub const CREATE_REQUEST: u32 = 0xB028_4270;
    pub const SET_AUTH_INFO_CALLBACK: u32 = 0xE0A3_A88D;
    pub const SET_REDIRECT_CALLBACK: u32 = 0x4E08_167D;
    pub const GET_ALL_RESPONSE_HEADERS: u32 = 0x11F6_C27F;
    pub const PARSE_RESPONSE_HEADER: u32 = 0x03A6_C89E;
    pub const URI_BUILD: u32 = 0x4766_4424;
    pub const DELETE_CONNECTION: u32 = 0xF0F6_5C15;
    pub const CREATE_REQUEST_WITH_URL: u32 = 0xBD5D_A1D0;
    /// The `2` forms take the method as a STRING ("GET", "POST", ...).
    pub const CREATE_REQUEST2: u32 = 0x857D_9242;
    pub const CREATE_REQUEST_WITH_URL2: u32 = 0x1B6B_7983;
    pub const DELETE_REQUEST: u32 = 0x3D3D_29AD;
    pub const SET_CONNECT_TIMEOUT: u32 = 0x237C_A86E;
    pub const SET_SEND_TIMEOUT: u32 = 0x8AE3_F008;
    pub const SET_RECV_TIMEOUT: u32 = 0x94BF_196E;
    pub const SET_RESOLVE_TIMEOUT: u32 = 0x8455_B5B3;
    pub const SET_RESOLVE_RETRY: u32 = 0x9AB5_6EA7;
    pub const SET_REQUEST_CONTENT_LENGTH: u32 = 0x37C3_0C90;
    pub const URI_ESCAPE: u32 = 0x1DA2_A673;
    pub const ADD_REQUEST_HEADER: u32 = 0x7B51_B122;
    pub const REMOVE_REQUEST_HEADER: u32 = 0x5EB5_F548;
    pub const SEND_REQUEST: u32 = 0x9CA5_8B99;
    pub const ABORT_REQUEST: u32 = 0xEA61_662F;
    pub const GET_STATUS_CODE: u32 = 0x2707_1691;
    pub const GET_RESPONSE_CONTENT_LENGTH: u32 = 0xF580_D304;
    pub const READ_DATA: u32 = 0x7EDE_3979;
    pub const SSL_LOAD_CERT: u32 = 0xAE8D_7C33;
    pub const SSL_SET_SSL_CALLBACK: u32 = 0xA092_6037;
    pub const SSL_GET_SSL_ERROR: u32 = 0x2B79_BDE0;
    pub const SSL_UNLOAD_CERT: u32 = 0x8577_833F;
    pub const SSL_ENABLE_OPTION: u32 = 0x9FBE_2869;
    pub const SSL_DISABLE_OPTION: u32 = 0xC6D6_0403;
    pub const GET_LAST_ERRNO: u32 = 0x9A68_C3DE;
    // Per-object switches, each with its getter - see `vita::http::set_switch`.
    pub const SET_AUTH_ENABLED: u32 = 0x11EC_42D0;
    pub const GET_AUTH_ENABLED: u32 = 0x6727_874C;
    pub const SET_AUTO_REDIRECT: u32 = 0x3489_1C3F;
    pub const GET_AUTO_REDIRECT: u32 = 0x6EAD_73EB;
    // The cookie jar. Enabling cookies and registering the receive callback are LOCAL
    // settings on the template/connection/request; reading a cookie back asks the jar,
    // which is empty because no response was ever received. See `vita::http`.
    pub const SET_COOKIE_ENABLED: u32 = 0xAEE5_73A3;
    /// The getter half of [`SET_COOKIE_ENABLED`]. Registered with it so the setting can
    /// be read back the way the library reads it back, rather than being written into a
    /// field nothing ever asks for.
    pub const GET_COOKIE_ENABLED: u32 = 0x1B6E_F66E;
    pub const SET_COOKIE_RECV_CALLBACK: u32 = 0xD4F3_2A23;
    pub const GET_COOKIE: u32 = 0x7022_0BFA;
    /// `sceHttpGetMemoryPoolStats`: the pool `sceHttpInit` was handed, and how much of it is
    /// in use.
    pub const GET_MEMORY_POOL_STATS: u32 = 0xF98C_DFA9;
    /// `sceSslGetMemoryPoolStats` (SceSsl, `0xCAF5_F2E9`, `vita-headers/db/360/SceLibSsl.yml`):
    /// the same question of `sceSslInit`'s pool.
    pub const SSL_GET_MEMORY_POOL_STATS: u32 = 0xBD20_3262;
}

/// SceIme (libime): the on-screen keyboard - see `vita::ime`.
pub mod ime {
    pub const OPEN: u32 = 0x0E05_0613;
    pub const UPDATE: u32 = 0x71D6_898A;
    pub const CLOSE: u32 = 0x889A_8421;
    pub const SET_TEXT: u32 = 0xF3BD_9A76;
    pub const SET_CARET: u32 = 0xD834_2D2A;
    pub const SET_PREEDIT_GEOMETRY: u32 = 0x7B1E_FAA5;
}

/// NpCommon, NpBasic, NpCommerce2, Lookup, WordFilter and SceNearUtil - see `vita::np`.
pub mod np {
    pub const NP_CMP_NP_ID: u32 = 0xFB8D_82E5;
    pub const NP_SET_PLATFORM_TYPE: u32 = 0xE807_D0BC;
    pub const NP_BASIC_GET_BLOCK_LIST_ENTRY_COUNT: u32 = 0x407E_1E6F;
    pub const NP_BASIC_GET_BLOCK_LIST_ENTRIES: u32 = 0x1211_AE8E;
    pub const NP_BASIC_GET_GAME_PRESENCE_OF_FRIEND: u32 = 0xEF8A_91BC;
    // The join-game acknowledgement: a friend asks to join this title's session and the
    // title answers through the handler it registered.
    pub const NP_BASIC_REGISTER_JOIN_GAME_ACK_HANDLER: u32 = 0xE02A_445C;
    pub const NP_BASIC_UNREGISTER_JOIN_GAME_ACK_HANDLER: u32 = 0x2A76_4628;
    pub const NP_BASIC_JOIN_GAME_ACK_RESPONSE_SEND: u32 = 0x8C90_CC09;
    pub const NP_COMMERCE2_ABORT_REQ: u32 = 0xE748_6A60;
    pub const NP_COMMERCE2_DESTROY_GET_PRODUCT_INFO_LIST_RESULT: u32 = 0x24D3_FE34;
    pub const NP_COMMERCE2_SHOW_PS_STORE_ICON: u32 = 0x84E5_6A6D;
    pub const NP_COMMERCE2_HIDE_PS_STORE_ICON: u32 = 0xFFC8_B18B;
    pub const NP_LOOKUP_ABORT_REQUEST: u32 = 0x0275_87C4;
    pub const NP_LOOKUP_NP_ID: u32 = 0xB1A1_4879;
    pub const NP_LOOKUP_USER_PROFILE: u32 = 0x6A1B_F429;
    pub const NP_LOOKUP_WAIT_ASYNC: u32 = 0xCF95_6F23;
    pub const NP_WORD_FILTER_INIT: u32 = 0x0128_4C6E;
    pub const NP_WORD_FILTER_TERM: u32 = 0x7D14_0F70;
    pub const NP_WORD_FILTER_CREATE_TITLE_CTX: u32 = 0x1075_589C;
    pub const NP_WORD_FILTER_DELETE_TITLE_CTX: u32 = 0xB4E5_A189;
    pub const NP_WORD_FILTER_CREATE_REQUEST: u32 = 0x7183_047C;
    pub const NP_WORD_FILTER_DELETE_REQUEST: u32 = 0x6690_D8E2;
    pub const NP_WORD_FILTER_ABORT_REQUEST: u32 = 0x36DA_662E;
    pub const NP_WORD_FILTER_SANITIZE_COMMENT_ASYNC: u32 = 0x40EC_7271;
    pub const NP_WORD_FILTER_POLL_ASYNC: u32 = 0xBAE4_CD1F;
    pub const NEAR_INITIALIZE: u32 = 0xBBCA_5813;
    pub const NEAR_FINALIZE: u32 = 0xFF3B_C581;
    pub const NEAR_REFRESH: u32 = 0x2ED3_6EE2;
    pub const NEAR_SET_GIFT: u32 = 0x146B_E236;
    pub const NEAR_GET_GIFT: u32 = 0xDB8B_AC35;
    pub const NEAR_DELETE_GIFT: u32 = 0x5202_1026;
    pub const NEAR_GET_DISCOVERED_GIFTS: u32 = 0xDE6F_0859;
    pub const NEAR_GET_NEIGHBORS: u32 = 0xAD26_4F5F;
    pub const NEAR_GET_DISCOVERED_GIFT_INFO: u32 = 0x773A_BEA9;
    pub const NEAR_GET_DISCOVERED_GIFT_SENDER: u32 = 0xEFE6_F060;
    pub const NEAR_GET_DISCOVERED_GIFT_STATUS: u32 = 0xA64D_9D38;
    pub const NEAR_CONVERT_DISCOVERED_GIFT_PARAM: u32 = 0x80D6_C552;
    pub const NEAR_DELETE_DISCOVERED_GIFT: u32 = 0x8CBE_B2DA;
    pub const NEAR_OPEN_DISCOVERED_GIFT_IMAGE: u32 = 0xF8C1_5008;
    pub const NEAR_READ_DISCOVERED_GIFT_IMAGE: u32 = 0x2364_D6BD;
    pub const NEAR_CLOSE_DISCOVERED_GIFT_IMAGE: u32 = 0x88A6_8D20;
    pub const NEAR_OPEN_RECEIVED_GIFT_DATA: u32 = 0x0680_7CA3;
    pub const NEAR_READ_RECEIVED_GIFT_DATA: u32 = 0xB141_45DD;
    pub const NEAR_CLOSE_RECEIVED_GIFT_DATA: u32 = 0x2F35_C196;
    pub const NEAR_FINALIZE_AND_LAUNCH_NEAR_APP: u32 = 0x3F3F_6D92;
    pub const NEAR_LAUNCH_NEAR_APP_FOR_UPDATE: u32 = 0xF339_8774;
}

/// SceLiveAreaUtil: the title's own LiveArea gate (see [`crate::vita::livearea`]).
/// From `vita-headers/db/360/SceLiveAreaUtil.yml`, library `SceLiveAreaUtil`
/// (`0x5303_CB07`) - the db has the NIDs even though nothing published has the
/// interface.
pub mod livearea {
    pub const GET_FRAME_REVISION: u32 = 0xD6EE_2214;
    pub const GET_FRAME_USER_DATA: u32 = 0xD6FD_367F;
}

/// SceAudioIn: the microphone, modelled as MUTED (see [`crate::vita::audioin`]).
/// From `vita-headers/db/360/SceAudioin.yml`, library `SceAudioIn` (`0xF8DC_61A3`).
pub mod audioin {
    pub const OPEN_PORT: u32 = 0x39B5_0DC1;
    pub const RELEASE_PORT: u32 = 0x3A61_B8C4;
    pub const INPUT: u32 = 0x638A_DD2D;
    pub const GET_ADOPT: u32 = 0x566A_C433;
    pub const GET_STATUS: u32 = 0x2F94_0377;
}

/// ScePgf: the PSP-compatible font API (see [`crate::vita::pgf`]). From
/// `vita-headers/db/360/SceLibPgf.yml`, library `ScePgf` (`0x9F35_04F2`).
pub mod pgf {
    pub const NEW_LIB: u32 = 0x1055_ABA3;
    pub const DONE_LIB: u32 = 0x07EE_1733;
    pub const OPEN: u32 = 0xBD2D_FCFF;
    pub const OPEN_USER_MEMORY: u32 = 0xB23E_D47C;
    pub const OPEN_USER_FILE: u32 = 0xE260_E740;
    pub const FIND_OPTIMUM_FONT: u32 = 0x8DFB_AE1B;
    pub const CLOSE: u32 = 0x4A72_93E9;
    pub const GET_CHAR_INFO: u32 = 0x6FD1_BA65;
    pub const GET_FONT_INFO: u32 = 0xF941_4FA2;
    pub const GET_CHAR_GLYPH_IMAGE: u32 = 0xAB45_AAD3;
}

/// `SceLibXml`: the C++ XML library (see [`crate::vita::sce_xml`]). Every name here is
/// the DEMANGLED form of the symbol the NID belongs to, so the constant's name carries
/// the signature: `..._EY` takes an `unsigned long long`, `..._EPKNS0_6StringEb` a
/// `const String*` and a `bool`. From `vita-headers/db/360/SceLibXml.yml`, library
/// `SceLibXml` (`0xC2B2_2E99`).
pub mod xml {
    /// `sce::Xml::MemAllocator::MemAllocator()` / `~MemAllocator()`
    pub const MEM_ALLOCATOR_CTOR: u32 = 0xE982_E681;
    pub const MEM_ALLOCATOR_DTOR: u32 = 0x1BE0_22EA;
    /// `sce::Xml::Initializer::Initializer()` / `~Initializer()` / `initialize(const InitParameter*)`
    pub const INITIALIZER_CTOR: u32 = 0xBF13_FDE6;
    pub const INITIALIZER_DTOR: u32 = 0xB454_7C88;
    pub const INITIALIZER_INITIALIZE: u32 = 0xECFA_6A2A;
    /// `sce::Xml::Dom::DocumentBuilder::...`
    pub const BUILDER_CTOR: u32 = 0x7024_92EA;
    pub const BUILDER_DTOR: u32 = 0x19D0_E024;
    pub const BUILDER_INITIALIZE: u32 = 0xBBAC_FE87;
    pub const BUILDER_GET_DOCUMENT: u32 = 0x1A29_526B;
    pub const BUILDER_SET_RESOLVE_ENTITY: u32 = 0xA243_1C2B;
    pub const BUILDER_SET_SKIP_IGNORABLE_TEXT: u32 = 0xB8C4_D13C;
    pub const BUILDER_SET_SKIP_IGNORABLE_WHITESPACE: u32 = 0xF351_D753;
    pub const BUILDER_PARSE: u32 = 0x7744_DD14;
    /// `sce::Xml::Dom::Document::...`
    pub const DOCUMENT_DTOR: u32 = 0xFB20_7925;
    pub const DOCUMENT_GET_ROOT: u32 = 0xB34D_9672;
    pub const DOCUMENT_GET_FIRST_CHILD: u32 = 0x3028_E05D;
    pub const DOCUMENT_GET_SIBLING: u32 = 0xE3D0_A78A;
    pub const DOCUMENT_GET_FIRST_ATTR: u32 = 0xEC85_6072;
    pub const DOCUMENT_GET_NODE_NAME: u32 = 0x471A_22E8;
    pub const DOCUMENT_GET_NODE_TYPE: u32 = 0x62D3_CB44;
    pub const DOCUMENT_GET_TEXT: u32 = 0x36AC_FF5E;
    /// `sce::Xml::Dom::Node::...`
    pub const NODE_CTOR: u32 = 0x088C_100E;
    pub const NODE_DTOR: u32 = 0x8F2E_B967;
    pub const NODE_GET_NODE_NAME: u32 = 0xE126_9956;
    pub const NODE_GET_NODE_VALUE: u32 = 0x4F2D_5541;
    /// `sce::Xml::String::String()`
    pub const STRING_CTOR: u32 = 0xA175_02C1;
}

/// SceLibDbg: the title's own assertion and logging handlers.
pub mod dbg {
    pub const ASSERTION_HANDLER: u32 = 0x1AF3_678B;
    pub const LOGGING_HANDLER: u32 = 0x6605_AB19;
}

/// SceProcessmgr function NIDs: process parameters and the standard IO handles the
/// libc crt fetches during startup.
pub mod processmgr {
    pub const GET_PROCESS_PARAM: u32 = 0x2BE3_E066;
    pub const GET_STDIN: u32 = 0xC172_7F59;
    pub const GET_STDOUT: u32 = 0xE5AA_625C;
    pub const GET_STDERR: u32 = 0xFA5E_3ADA;
    pub const LIBC_TIME: u32 = 0x0039_BE45;
    pub const LIBC_CLOCK: u32 = 0x9E45_DA09;
    /// sceKernelPowerTick: reset the idle/power-save countdown. No power management
    /// off-console, so it is an accepted no-op.
    pub const POWER_TICK: u32 = 0x2252_890C;
    /// sceKernelPowerLock / Unlock: hold off (and release) the idle power-down - which, like
    /// the tick, has nothing to act on off-console.
    pub const POWER_LOCK: u32 = 0x7AA7_3378;
    pub const POWER_UNLOCK: u32 = 0x466C_0CBD;
    pub const GET_CURRENT_PROCESS: u32 = 0xCD24_8267;
    pub const GET_REMOTE_PROCESS_TIME: u32 = 0xE6E9_FCA3;
    pub const LIBC_GETTIMEOFDAY: u32 = 0x4B87_9059;
    pub const CALL_ABORT_HANDLER: u32 = 0xEB6E_50BB;
    pub const LIBC_GMTIME_R: u32 = 0xBCA4_37CD;
    pub const LIBC_LOCALTIME_R: u32 = 0x94F0_41ED;
    pub const LIBC_MKTIME: u32 = 0x890B_DC39;
}

/// System and online-service NIDs the boot path touches (SceSysmodule, SceNet,
/// SceNetCtl, SceHttp, SceSsl, SceNpManager, SceNpBasic, SceRtc, SceFios2, and the
/// libult object manager). Off-console these have no backing service, so they are
/// serviced as "initialized but offline": init succeeds, connection state reads as
/// disconnected, and callback registration succeeds without ever firing.
pub mod services {
    // SceSysmodule.
    pub const SYSMODULE_IS_LOADED: u32 = 0x5309_9B7A;
    // SceNet / SceNetCtl.
    pub const NET_INIT: u32 = 0xEB03_E265;
    pub const NET_CTL_INIT: u32 = 0x495C_A1DB;
    /// `int sceNetGetMacAddress(SceNetEtherAddr *addr, int flags)` - see `services::net_get_mac_address`.
    pub const NET_GET_MAC_ADDRESS: u32 = 0x06C0_5518;
    pub const NET_CTL_INET_GET_STATE: u32 = 0x6D26_AC68;
    pub const NET_CTL_INET_GET_INFO: u32 = 0xB26D_07F3;
    pub const NET_CTL_INET_REGISTER_CALLBACK: u32 = 0xEAEE_6185;
    pub const NET_CTL_CHECK_CALLBACK: u32 = 0xDFFC_3ED4;
    // SceHttp / SceSsl.
    pub const HTTP_INIT: u32 = 0x2149_26D9;
    pub const SSL_INIT: u32 = 0x3C73_3316;
    // SceNpManager / SceNpBasic.
    pub const NP_INIT: u32 = 0x04D9_F484;
    pub const NP_REGISTER_SERVICE_STATE_CALLBACK: u32 = 0x4423_9C35;
    pub const NP_CHECK_CALLBACK: u32 = 0x3B0A_E9A9;
    pub const NP_BASIC_INIT: u32 = 0xEFB9_1A99;
    pub const NP_BASIC_REGISTER_HANDLER: u32 = 0x26E6_E048;
    pub const NP_BASIC_CHECK_CALLBACK: u32 = 0x2014_6AEC;
    pub const NP_BASIC_GET_FRIEND_LIST_ENTRY_COUNT: u32 = 0xDF41_F308;
    // SceRtc.
    pub const RTC_GET_CURRENT_CLOCK: u32 = 0x70FD_E8F1;
    pub const RTC_GET_CURRENT_CLOCK_LOCAL_TIME: u32 = 0x0572_EDDC;
    pub const RTC_GET_CURRENT_TICK: u32 = 0x23F7_9274;
    /// `sceRtcGetAccumulativeTime`: the current tick returned as a 64-bit VALUE in r0:r1,
    /// no pointer - the PSP-era form of `RTC_GET_CURRENT_TICK`, same unit and epoch.
    pub const RTC_GET_ACCUMULATIVE_TIME: u32 = 0x258B_E8EC;
    /// `sceRtcGetTickResolution`: ticks per second in the unit every other SceRtc
    /// entry point speaks. Ours must agree with what `RTC_GET_CURRENT_TICK` writes.
    pub const RTC_GET_TICK_RESOLUTION: u32 = 0x8113_13B3;
    pub const RTC_GET_TICK: u32 = 0xF2B2_38E2;
    pub const RTC_GET_TIME64_T: u32 = 0xC995_DE02;
    /// `sceRtcGetTime_t`: the 32-bit `time_t` sibling of `RTC_GET_TIME64_T`.
    pub const RTC_GET_TIME_T: u32 = 0x8DE6_FEB7;
    /// `sceRtcGetWin32FileTime`: a broken-down time as a Windows FILETIME (100 ns units since
    /// 1601-01-01 UTC).
    pub const RTC_GET_WIN32_FILE_TIME: u32 = 0x8A95_E119;
    pub const RTC_GET_CURRENT_NETWORK_TICK: u32 = 0xCDDD_25FE;
    pub const RTC_SET_TICK: u32 = 0xCD89_F464;
    pub const RTC_CONVERT_UTC_TO_LOCAL_TIME: u32 = 0x1282_C436;
    pub const RTC_CONVERT_LOCAL_TIME_TO_UTC: u32 = 0x0A05_E201;
    // The sceRtcTickAdd* family. The count is a 64-bit SceLong64 for the first four and a
    // plain int for the rest - see `rtc_tick_add_fixed`, where that distinction is read.
    pub const RTC_TICK_ADD_TICKS: u32 = 0x4559_E2DB;
    pub const RTC_TICK_ADD_MICROSECONDS: u32 = 0xAE26_D920;
    pub const RTC_TICK_ADD_SECONDS: u32 = 0x979A_FD79;
    pub const RTC_TICK_ADD_MINUTES: u32 = 0x4C35_8871;
    pub const RTC_TICK_ADD_HOURS: u32 = 0x6F19_3F55;
    pub const RTC_TICK_ADD_DAYS: u32 = 0x58DE_3C70;
    pub const RTC_TICK_ADD_WEEKS: u32 = 0xE713_C640;
    pub const RTC_TICK_ADD_MONTHS: u32 = 0x6321_B4AA;
    pub const RTC_TICK_ADD_YEARS: u32 = 0xDF6C_3E1B;
    // SceMotion.
    pub const MOTION_GET_STATE: u32 = 0xBDB3_2767;
    // SceFios2 overlay + libult object manager.
    pub const FIOS_OVERLAY_GET_LIST: u32 = 0x1DD8_08D1;
    pub const FIOS_OVERLAY_THREAD_SET_DISABLED: u32 = 0x7032_1220;
    pub const FIOS_OVERLAY_GET_RECOMMENDED_SCHEDULER: u32 = 0xF5C1_F928;
    /// The rest of the user-side `...02` overlay calls: the same arguments and the same
    /// `SceFiosOverlay` (0x258 bytes) as the kernel calls they front.
    pub const FIOS_OVERLAY_ADD_FOR_PROCESS: u32 = 0x6C4B_E9CD;
    pub const FIOS_OVERLAY_GET_INFO_FOR_PROCESS: u32 = 0xAB7B_4213;
    pub const FIOS_OVERLAY_MODIFY_FOR_PROCESS: u32 = 0xCA38_8053;
    pub const FIOS_OVERLAY_REMOVE_FOR_PROCESS: u32 = 0xE5D1_B6F5;
    pub const FIOS_OVERLAY_RESOLVE_SYNC: u32 = 0x9C3A_AAF0;
    pub const FIOS_OVERLAY_RESOLVE_WITH_RANGE_SYNC: u32 = 0x61C4_AAC4;
    pub const FIOS_OVERLAY_THREAD_IS_DISABLED: u32 = 0x23B8_DB1D;
    pub const ULOBJ_REGISTER_PROTOCOL_REVISION: u32 = 0x50F2_F2AA;
    // SceAppUtil: app utility init + system parameters (language, button assign, ...).
    pub const APPUTIL_INIT: u32 = 0xDAFF_E671;
    pub const APPUTIL_SYSTEM_PARAM_GET_INT: u32 = 0x5DFB_9CA0;
    pub const APPUTIL_APP_PARAM_GET_INT: u32 = 0xCD7F_D67A;
    pub const LIVE_AREA_GET_STATUS: u32 = 0x7FE5_B83F;
    pub const LIVE_AREA_UPDATE_FRAME_ASYNC: u32 = 0xD330_285D;
    /// The synchronous spelling of the tile update - same no-op off-console.
    pub const LIVE_AREA_UPDATE_FRAME_SYNC: u32 = 0xCFCE_DE95;
    pub const APPUTIL_DRM_OPEN: u32 = 0x2DB7_BE3B;
    pub const APPUTIL_DRM_CLOSE: u32 = 0x6A14_0498;
    pub const APPUTIL_SAVEDATA_SLOT_GET_PARAM: u32 = 0x93F0_D89F;
    pub const APPUTIL_SAVEDATA_SLOT_CREATE: u32 = 0x7E8F_E96A;
    pub const APPUTIL_SAVEDATA_SLOT_SET_PARAM: u32 = 0x9863_0136;
    pub const APPUTIL_SAVEDATA_SLOT_DELETE: u32 = 0x266A_7646;
    pub const APPUTIL_SAVEDATA_DATA_SAVE: u32 = 0x6076_47BA;
    pub const APPUTIL_SAVE_SAFE_MEMORY: u32 = 0x9D8A_C677;
    pub const APPUTIL_LOAD_SAFE_MEMORY: u32 = 0x3424_D772;
    pub const APPUTIL_SAVEDATA_DATA_REMOVE: u32 = 0xD1C6_AB8E;
    pub const APPUTIL_SAVEDATA_GET_QUOTA: u32 = 0xC560_E716;
    pub const APPUTIL_RECEIVE_APP_EVENT: u32 = 0xEE0D_BED9;
    pub const APPUTIL_APP_EVENT_PARSE_NEAR_GIFT: u32 = 0x7738_0601;
    pub const APPUTIL_APP_EVENT_PARSE_NP_BASIC_JOINABLE_PRESENCE: u32 = 0x28C7_D4F6;
    pub const APPUTIL_APP_EVENT_PARSE_NP_INVITE_MESSAGE: u32 = 0xA249_6814;
    pub const APPUTIL_APP_EVENT_PARSE_LIVE_AREA: u32 = 0x0F4E_E55F;
    pub const APPUTIL_APP_EVENT_PARSE_NP_APP_DATA_MESSAGE: u32 = 0x6BED_9B58;
    // SceNetCtl async results, SceAppMgr, SceRtc, SceMotion, and the one-call services.
    pub const NET_CTL_INET_GET_RESULT: u32 = 0x6B20_EC02;
    pub const NET_CTL_ADHOC_GET_RESULT: u32 = 0x7AE0_ED19;
    // --- The console's shell side, for system-mode homebrew: see `vita::shell`. ---
    /// `sceAppMgrLaunchAppByUri`
    pub const APPMGR_LAUNCH_APP_BY_URI: u32 = 0x003C_634F;
    /// `sceAppMgrLaunchAppByName`
    pub const APPMGR_LAUNCH_APP_BY_NAME: u32 = 0xC9C7_7E21;
    /// `sceAppMgrLaunchAppByName2`
    pub const APPMGR_LAUNCH_APP_BY_NAME2: u32 = 0x4294_5D67;
    /// `sceAppMgrGetAppParam`
    pub const APPMGR_GET_APP_PARAM: u32 = 0x9B24_22E0;
    /// `sceAppMgrGameDataMount`
    pub const APPMGR_GAME_DATA_MOUNT: u32 = 0x4993_876C;
    /// `sceAppMgrUmount`
    pub const APPMGR_UMOUNT: u32 = 0x5E37_5921;
    /// `sceAppMgrGetDevInfo`
    pub const APPMGR_GET_DEV_INFO: u32 = 0x6770_5391;
    /// `sceShellUtilLock`
    pub const SHELL_UTIL_LOCK: u32 = 0xA953_7233;
    /// `sceShellUtilUnlock`
    pub const SHELL_UTIL_UNLOCK: u32 = 0x21A6_CF54;
    /// `scePromoterUtilityDeletePkg`
    pub const PROMOTER_UTILITY_DELETE_PKG: u32 = 0x7D46_752F;
    /// `scePromoterUtilityPromotePkgWithRif`
    pub const PROMOTER_UTILITY_PROMOTE_PKG_WITH_RIF: u32 = 0x8664_1BC6;
    /// `sceRegMgrGetKeyInt`
    pub const REG_MGR_GET_KEY_INT: u32 = 0x16DD_F3DC;
    /// `sceRegMgrGetKeyStr`
    pub const REG_MGR_GET_KEY_STR: u32 = 0xE188_382F;
    /// `sceKernelGetSystemSwVersion`
    pub const KERNEL_GET_SYSTEM_SW_VERSION: u32 = 0x5182_E212;
    /// `sceKernelLoadStartModule`
    pub const KERNEL_LOAD_START_MODULE: u32 = 0x2DCC_4AFA;
    /// `sceKernelStopUnloadModule`
    pub const KERNEL_STOP_UNLOAD_MODULE: u32 = 0x2415_F8A4;
    /// `_vshKernelSearchModuleByName`
    pub const VSH_SEARCH_MODULE_BY_NAME: u32 = 0x232F_0EEE;
    /// `taiLoadKernelModule`
    pub const TAI_LOAD_KERNEL_MODULE: u32 = 0xD6D0_86E4;
    /// `taiStartKernelModuleForUser`
    pub const TAI_START_KERNEL_MODULE_FOR_USER: u32 = 0xA9EB_128E;
    /// `taiStopUnloadKernelModuleForUser`
    pub const TAI_STOP_UNLOAD_KERNEL_MODULE_FOR_USER: u32 = 0x4C1D_F0F8;
    /// `scePowerRequestColdReset`
    pub const POWER_REQUEST_COLD_RESET: u32 = 0x0442_D852;
    /// `sceNetEtherNtostr`
    pub const NET_ETHER_NTOSTR: u32 = 0x8433_4EB2;
    /// `sqlite3_open_v2`
    pub const SQLITE3_OPEN_V2: u32 = 0xA1E9_8A41;
    /// `sqlite3_close`
    pub const SQLITE3_CLOSE: u32 = 0x7DF9_4B79;
    /// `sqlite3_prepare_v2`
    pub const SQLITE3_PREPARE_V2: u32 = 0xBC4B_DCF4;
    /// `sqlite3_finalize`
    pub const SQLITE3_FINALIZE: u32 = 0xB656_B7E2;
    /// `sqlite3_step`
    pub const SQLITE3_STEP: u32 = 0xCA87_55B7;
    /// `sqlite3_bind_text`
    pub const SQLITE3_BIND_TEXT: u32 = 0x613A_B709;
    /// `sceShellUtilInitEvents`
    pub const SHELL_UTIL_INIT_EVENTS: u32 = 0xE8AD_11EC;
    /// `scePromoterUtilityInit`
    pub const PROMOTER_UTILITY_INIT: u32 = 0x9345_1536;
    /// `scePromoterUtilityExit`
    pub const PROMOTER_UTILITY_EXIT: u32 = 0xC95D_24A6;
    /// `sceSysmoduleLoadModuleInternal`
    pub const SYSMODULE_LOAD_MODULE_INTERNAL: u32 = 0x2399_BF45;
    /// `sceSysmoduleLoadModuleInternalWithArg`
    pub const SYSMODULE_LOAD_MODULE_INTERNAL_WITH_ARG: u32 = 0xC3C2_6339;
    /// `sceSysmoduleUnloadModuleInternal`
    pub const SYSMODULE_UNLOAD_MODULE_INTERNAL: u32 = 0xFF20_6B19;
    /// `sceSysmoduleUnloadModuleInternalWithArg`
    pub const SYSMODULE_UNLOAD_MODULE_INTERNAL_WITH_ARG: u32 = 0xA2F4_0C4C;
    /// `sceAppUtilMusicMount`
    pub const APPUTIL_MUSIC_MOUNT: u32 = 0xB5ED_CBFF;
    /// `sceSqliteConfigMallocMethods`
    pub const SQLITE_CONFIG_MALLOC_METHODS: u32 = 0x2034_E5B7;
    /// `sqlite3_column_text`
    pub const SQLITE3_COLUMN_TEXT: u32 = 0x8E68_D270;
    /// `sqlite3_column_int`
    pub const SQLITE3_COLUMN_INT: u32 = 0xE5B6_BA01;
    pub const APPMGR_LOAD_EXEC: u32 = 0xE677_4ABC;
    pub const APPMGR_RECEIVE_SYSTEM_EVENT: u32 = 0x10B5_765F;
    pub const RTC_SET_TIME64_T: u32 = 0xA6C3_6B6A;
    pub const MOTION_SET_DEADBAND: u32 = 0x917E_A390;
    pub const MOTION_SET_ANGLE_THRESHOLD: u32 = 0xDACB_2A41;
    pub const MOTION_GET_ANGLE_THRESHOLD: u32 = 0x499B_6C87;
    /// SceAppMgr's memory budget report.
    pub const APP_MGR_GET_BUDGET_INFO: u32 = 0x5F00_F261;
    /// SceSharedFb: the shell's framebuffer, which a system-mode homebrew draws into
    /// directly instead of owning display buffers of its own.
    pub const SHARED_FB_OPEN: u32 = 0xB358_E1B6;
    pub const SHARED_FB_CLOSE: u32 = 0x33DA_3428;
    pub const SHARED_FB_BEGIN: u32 = 0x7206_7C6B;
    pub const SHARED_FB_END: u32 = 0xFC5A_62B6;
    pub const SHARED_FB_GET_INFO: u32 = 0x8199_54FB;
    pub const MOTION_SET_TILT_CORRECTION: u32 = 0xAF09_FCDB;
    pub const MOTION_GET_DEADBAND: u32 = 0x112E_0EAE;
    pub const MOTION_GET_TILT_CORRECTION: u32 = 0xC165_2201;
    pub const MOTION_ROTATE_YAW: u32 = 0x20F0_0078;
    /// `sceRtcGetDayOfWeek` and the RFC 3339 formatter (local time - which is UTC here).
    pub const RTC_GET_DAY_OF_WEEK: u32 = 0x2F35_31EB;
    pub const RTC_FORMAT_RFC3339_LOCAL_TIME: u32 = 0x7422_50A9;
    /// The rest of the SceRtcUser calendar arithmetic: each a pure function of its
    /// arguments over the same proleptic-Gregorian construction as the members above.
    pub const RTC_FORMAT_RFC3339: u32 = 0xCCEA_2B54;
    /// `sceRtcFormatRFC2822LocalTime`: the same tick, as an RFC 2822 (mail) date in local time.
    pub const RTC_FORMAT_RFC2822_LOCAL_TIME: u32 = 0x42CA_8EB5;
    pub const RTC_GET_DAYS_IN_MONTH: u32 = 0x49EB_4556;
    pub const RTC_IS_LEAP_YEAR: u32 = 0xF17F_D8B5;
    pub const RTC_CHECK_VALID: u32 = 0xD762_2935;
    pub const RTC_COMPARE_TICK: u32 = 0xC738_5158;
    pub const RTC_SET_TIME_T: u32 = 0x3A33_2F81;
    pub const RTC_SET_WIN32_FILE_TIME: u32 = 0xA79A_8846;
    pub const RTC_GET_DOS_TIME: u32 = 0x92AB_EBAF;
    pub const RTC_SET_DOS_TIME: u32 = 0xF8B2_2B07;
    /// `sceAppMgrAcquireBgmPort`: claim the shared background-music port.
    pub const APPMGR_ACQUIRE_BGM_PORT: u32 = 0xAFCE_AB96;
    /// `sceAppMgrReleaseBgmPort`: give it back. The pair has to exist together - a title
    /// that acquires on one screen and releases on the next would hard-fail at the
    /// release having been told the acquire worked.
    pub const APPMGR_RELEASE_BGM_PORT: u32 = 0xF371_7E37;
    /// `_sceRazorCpuWriteFiberUltPkt`: a marker packet for the CPU profiler.
    pub const RAZOR_CPU_WRITE_FIBER_ULT_PKT: u32 = 0x409D_966A;
    /// SceUlobjDbg, the ULT object debugger. Unnamed on the henkaku wiki's NID list; the
    /// ROLES are read off the two call sites in `libult.suprx`, which is the only module
    /// that imports them - see the dispatch group. Registration and its counterpart.
    pub const ULOBJ_DBG_REGISTER: u32 = 0xD7F0_F610;
    pub const ULOBJ_DBG_UNREGISTER: u32 = 0xF9C0_F5DA;
    pub const SHUTTER_SOUND_PLAY: u32 = 0x7FFB_6D79;
    pub const PHOTO_EXPORT_FROM_DATA: u32 = 0x7051_2321;
    // SceNp: service state, the friend/presence surface, lookup requests and the
    // authentication (ticket / entitlement) surface. All modelled OFFLINE.
    pub const NP_GET_SERVICE_STATE: u32 = 0x5406_0DF6;
    pub const NP_ACTIVITY_POST_STATUS: u32 = 0xBC7F_DC77;
    pub const NP_BASIC_UNREGISTER_HANDLER: u32 = 0x050A_E072;
    pub const NP_BASIC_SET_IN_GAME_PRESENCE: u32 = 0x51D7_5562;
    pub const NP_BASIC_GET_GAME_JOINING_PRESENCE: u32 = 0x8632_49CB;
    pub const NP_BASIC_GET_FRIEND_LIST_ENTRIES: u32 = 0xFF07_E787;
    pub const NP_LOOKUP_CREATE_TITLE_CTX: u32 = 0x5110_E17E;
    pub const NP_LOOKUP_DELETE_REQUEST: u32 = 0x8B60_8BF6;
    pub const NP_LOOKUP_USER_PROFILE_ASYNC: u32 = 0xE528_5E0F;
    pub const NP_LOOKUP_POLL_ASYNC: u32 = 0xFCDB_A234;
    pub const NP_AUTH_CREATE_START_REQUEST: u32 = 0xED42_079F;
    pub const NP_AUTH_DESTROY_REQUEST: u32 = 0x14FC_18AF;
    pub const NP_AUTH_GET_TICKET: u32 = 0x5960_8D1C;
    pub const NP_AUTH_GET_TICKET_PARAM: u32 = 0xC1E2_3E01;
    pub const NP_AUTH_GET_ENTITLEMENT_BY_ID: u32 = 0xF938_42F0;
    pub const NP_AUTH_GET_ENTITLEMENT_ID_LIST: u32 = 0x3377_CD37;
    // SceAppMgr: app-lifecycle state poll (system/app event counts, overlay flag).
    pub const APP_MGR_GET_APP_STATE: u32 = 0x5E86_319A;
    pub const APP_MGR_IS_GAME_PROGRAM: u32 = 0xFFF8_F7F0;
    /// `sceAppMgrSetNetworkDisconnectionWarningDialogState`: whether the system may warn
    /// when the network drops during this title.
    pub const APP_MGR_SET_NETWORK_DISCONNECTION_WARNING_DIALOG_STATE: u32 = 0xE352_B29C;
    // SceNpScore / SceNpManager: online leaderboards and account identity.
    pub const NP_SCORE_INIT: u32 = 0x0433_069F;
    pub const NP_SCORE_TERM: u32 = 0x2050_F98F;
    pub const NP_SCORE_CREATE_TITLE_CTX: u32 = 0x5685_F225;
    pub const NP_MANAGER_GET_NP_ID: u32 = 0x3C94_B4B4;
    pub const NP_MANAGER_GET_ACCOUNT_REGION: u32 = 0xFE83_5967;
    pub const NP_MANAGER_GET_CONTENT_RATING_FLAG: u32 = 0xAF00_73B2;
    pub const NP_MANAGER_GET_CHAT_RESTRICTION_FLAG: u32 = 0x60C5_75B1;
    // SceNpUtility: online player lookup (NP id -> profile). No PSN session off-console.
    pub const NP_LOOKUP_CREATE_REQUEST: u32 = 0x9E42_E922;
    // SceNpMessage: server message sync - unreachable off-console (signed out).
    pub const NP_MESSAGE_SYNC_MESSAGE: u32 = 0x35BE_21C5;
    // SceNpTus: title user storage (online cloud stats) request - no session off-console.
    pub const NP_TUS_CREATE_REQUEST: u32 = 0x99DC_7420;
    // SceNpCommerce2: PS Store content check - store unreachable off-console (signed out).
    pub const NP_COMMERCE2_START_EMPTY_STORE_CHECK: u32 = 0x7132_EAA5;
    // The async store request's result poll - offline the request failed to reach the
    // server, so the poll reports the signed-out failure and the store check concludes.
    pub const NP_COMMERCE2_CREATE_SESSION_GET_RESULT: u32 = 0xAEE8_D3DF;
    pub const NP_COMMERCE2_CREATE_CTX: u32 = 0x123E_55F4;
    pub const NP_COMMERCE2_CREATE_SESSION_CREATE_REQ: u32 = 0xFDB3_9774;
    pub const NP_COMMERCE2_CREATE_SESSION_START: u32 = 0xBBDD_F866;
    // SceCommonDialog: the per-frame pump plus each dialog family's
    // Init/GetStatus/GetResult/Term lifecycle (see `services::dialog_*`).
    pub const COMMON_DIALOG_UPDATE: u32 = 0x9053_0F2F;
    pub const MSG_DIALOG_INIT: u32 = 0x755F_F270;
    pub const MSG_DIALOG_GET_STATUS: u32 = 0x4107_019E;
    pub const MSG_DIALOG_GET_RESULT: u32 = 0xBB3B_FC89;
    pub const MSG_DIALOG_TERM: u32 = 0x81AC_F695;
    /// `sceMsgDialogClose`: dismiss a running message dialog from the title's own side.
    pub const MSG_DIALOG_CLOSE: u32 = 0xC296_D396;
    pub const NP_PROFILE_DIALOG_INIT: u32 = 0x5E0A_FDF8;
    pub const NP_PROFILE_DIALOG_GET_STATUS: u32 = 0xFDFE_6042;
    pub const NP_PROFILE_DIALOG_GET_RESULT: u32 = 0x749C_AFFC;
    pub const NP_PROFILE_DIALOG_ABORT: u32 = 0x2B02_BE3F;
    pub const NP_PROFILE_DIALOG_TERM: u32 = 0x04B6_3D6F;
    pub const PHOTO_IMPORT_DIALOG_INIT: u32 = 0x73EE_7C9C;
    pub const PHOTO_IMPORT_DIALOG_GET_STATUS: u32 = 0x0322_06D8;
    pub const PHOTO_IMPORT_DIALOG_GET_RESULT: u32 = 0xD855_414C;
    pub const PHOTO_IMPORT_DIALOG_TERM: u32 = 0x7FE5_BD77;
    /// `sceCameraImportDialog{Init,GetStatus,GetResult,Term}`: a football title opens the
    /// camera picker at boot to offer a face capture.
    pub const CAMERA_IMPORT_DIALOG_INIT: u32 = 0xE525_BDB0;
    pub const CAMERA_IMPORT_DIALOG_GET_STATUS: u32 = 0x86AE_7314;
    pub const CAMERA_IMPORT_DIALOG_GET_RESULT: u32 = 0x7B33_9AA2;
    pub const CAMERA_IMPORT_DIALOG_TERM: u32 = 0x8ED0_C83C;
    pub const NET_CHECK_DIALOG_INIT: u32 = 0xA38A_4A0D;
    pub const NET_CHECK_DIALOG_GET_STATUS: u32 = 0x8027_292A;
    pub const NET_CHECK_DIALOG_GET_RESULT: u32 = 0xB05F_CE9E;
    pub const NET_CHECK_DIALOG_TERM: u32 = 0x8BE5_1C15;
    pub const SAVEDATA_DIALOG_INIT: u32 = 0xBF52_48FA;
    pub const SAVEDATA_DIALOG_GET_STATUS: u32 = 0x6E25_8046;
    pub const SAVEDATA_DIALOG_GET_SUB_STATUS: u32 = 0xBA05_42CA;
    pub const SAVEDATA_DIALOG_GET_RESULT: u32 = 0xB2FF_576E;
    pub const SAVEDATA_DIALOG_CONTINUE: u32 = 0x1919_2C8B;
    pub const SAVEDATA_DIALOG_FINISH: u32 = 0x6C49_924B;
    pub const SAVEDATA_DIALOG_SUB_CLOSE: u32 = 0x415D_6068;
    pub const SAVEDATA_DIALOG_TERM: u32 = 0x2192_A10A;
    pub const NP_MESSAGE_DIALOG_INIT: u32 = 0x4535_A358;
    pub const NP_MESSAGE_DIALOG_GET_STATUS: u32 = 0x2A0D_060F;
    pub const NP_MESSAGE_DIALOG_GET_RESULT: u32 = 0x7EC9_5C61;
    pub const NP_MESSAGE_DIALOG_ABORT: u32 = 0x47AB_6D04;
    pub const NP_MESSAGE_DIALOG_TERM: u32 = 0x7AB5_0F63;
    pub const MSG_DIALOG_ABORT: u32 = 0x0CC6_6115;
    // SceIme: the on-screen keyboard dialog.
    pub const IME_DIALOG_INIT: u32 = 0x1E70_43BF;
    pub const IME_DIALOG_GET_STATUS: u32 = 0xCF04_31FD;
    pub const IME_DIALOG_GET_RESULT: u32 = 0x2EB3_D046;
    pub const IME_DIALOG_ABORT: u32 = 0x594A_220E;
    pub const IME_DIALOG_TERM: u32 = 0x838A_3AF4;
    pub const NP_TROPHY_SETUP_DIALOG_INIT: u32 = 0x9E2C_02C9;
    pub const NP_TROPHY_SETUP_DIALOG_GET_STATUS: u32 = 0xC3A5_9547;
    pub const NP_TROPHY_SETUP_DIALOG_TERM: u32 = 0xA810_82DD;
    pub const STORE_CHECKOUT_DIALOG_INIT: u32 = 0x52EC_D8A5;
    pub const STORE_CHECKOUT_DIALOG_GET_STATUS: u32 = 0x7004_BB2E;
    pub const STORE_CHECKOUT_DIALOG_GET_RESULT: u32 = 0x07ED_1E26;
    pub const STORE_CHECKOUT_DIALOG_TERM: u32 = 0xB787_F4B0;
    pub const NP_SNS_FACEBOOK_DIALOG_INIT: u32 = 0x6821_F09B;
    pub const NP_SNS_FACEBOOK_DIALOG_GET_STATUS: u32 = 0x1476_50E8;
    pub const NP_SNS_FACEBOOK_DIALOG_GET_RESULT_LONG_TOKEN: u32 = 0xA868_2304;
    /// The rest of the common-dialog lifecycle: progress-bar updates on an open message or
    /// save-data dialog (nothing is drawn, so they succeed), and the aborts/terms that close
    /// a family the way its own Term does.
    pub const MSG_DIALOG_PROGRESS_BAR_INC: u32 = 0x7BE0_E08B;
    pub const MSG_DIALOG_PROGRESS_BAR_SET_MSG: u32 = 0x0150_A451;
    pub const MSG_DIALOG_PROGRESS_BAR_SET_VALUE: u32 = 0x9CDA_5E0D;
    pub const SAVEDATA_DIALOG_PROGRESS_BAR_INC: u32 = 0xBDE0_0A83;
    pub const SAVEDATA_DIALOG_PROGRESS_BAR_SET_VALUE: u32 = 0x5C32_2D1E;
    pub const NET_CHECK_DIALOG_ABORT: u32 = 0x2D8E_DF09;
    pub const NP_FRIEND_LIST_DIALOG_ABORT: u32 = 0x58FA_2062;
    pub const NP_SNS_FACEBOOK_DIALOG_ABORT: u32 = 0x7E22_AD33;
    pub const NP_SNS_FACEBOOK_DIALOG_TERM: u32 = 0xDE1F_3928;
    pub const NP_TROPHY_SETUP_DIALOG_ABORT: u32 = 0xDC34_6979;
    // SceTouch.
    pub const TOUCH_SET_SAMPLING_STATE: u32 = 0x1B9C_5D14;
    pub const TOUCH_GET_SAMPLING_STATE: u32 = 0x2653_1526;
    pub const TOUCH_READ: u32 = 0x169A_1D58;
    pub const TOUCH_PEEK: u32 = 0xFF08_2DF0;
    pub const TOUCH_GET_PANEL_INFO: u32 = 0x10A2_CA25;
    pub const TOUCH_ENABLE_TOUCH_FORCE: u32 = 0xB183_70C2;
    // SceCamera: the two hardware cameras. Modelled as NOT PRESENT (see `vita::camera`);
    // the prototypes and this NID set are published in `psp2/camera.h`.
    pub const CAMERA_OPEN: u32 = 0xA462_F801;
    pub const CAMERA_CLOSE: u32 = 0xCD6E_1CFC;
    pub const CAMERA_START: u32 = 0xA8FE_AE35;
    pub const CAMERA_STOP: u32 = 0x1DD9_C9CE;
    pub const CAMERA_READ: u32 = 0x79B5_C2DE;
    pub const CAMERA_GET_REVERSE: u32 = 0x44F6_043F;
    pub const CAMERA_SET_REVERSE: u32 = 0x1175_F477;
    pub const CAMERA_SET_BACKLIGHT: u32 = 0xAE07_1044;
    pub const CAMERA_SET_WHITE_BALANCE: u32 = 0x4D45_14AC;
    pub const CAMERA_IS_ACTIVE: u32 = 0x103A_75B8;
    pub const CAMERA_GET_ANTI_FLICKER: u32 = 0x9FDA_CB99;
    pub const CAMERA_GET_AUTO_CONTROL_HOLD: u32 = 0x06A2_1BBB;
    pub const CAMERA_GET_BACKLIGHT: u32 = 0x8DD1_292B;
    pub const CAMERA_GET_BRIGHTNESS: u32 = 0x85D5_951D;
    pub const CAMERA_GET_CONTRAST: u32 = 0x8FBE_84BE;
    pub const CAMERA_GET_DEVICE_LOCATION: u32 = 0x274E_F751;
    pub const CAMERA_GET_EV: u32 = 0x8B5E_6147;
    pub const CAMERA_GET_EFFECT: u32 = 0x7E8E_F3B2;
    pub const CAMERA_GET_EXPOSURE_CEILING: u32 = 0x5FA5_B1BB;
    pub const CAMERA_GET_GAIN: u32 = 0x2C36_D6F3;
    pub const CAMERA_GET_ISO: u32 = 0x4EBD_5C68;
    pub const CAMERA_GET_IMAGE_QUALITY: u32 = 0xE2AC_7BCE;
    pub const CAMERA_GET_NIGHTMODE: u32 = 0x12B6_FF26;
    pub const CAMERA_GET_NOISE_REDUCTION: u32 = 0xFEB9_9ACC;
    pub const CAMERA_GET_SATURATION: u32 = 0x624F_7653;
    pub const CAMERA_GET_SHARPNESS: u32 = 0xAA72_C3DC;
    pub const CAMERA_GET_SHARPNESS_OFF: u32 = 0x34CC_AF85;
    pub const CAMERA_GET_WHITE_BALANCE: u32 = 0xDBFF_A1DA;
    pub const CAMERA_GET_ZOOM: u32 = 0x06D3_816C;
    pub const CAMERA_SET_ANTI_FLICKER: u32 = 0xE312_958A;
    pub const CAMERA_SET_AUTO_CONTROL_HOLD: u32 = 0x3A0D_ABBD;
    pub const CAMERA_SET_BRIGHTNESS: u32 = 0x98D7_1588;
    pub const CAMERA_SET_CONTRAST: u32 = 0x06FB_2900;
    pub const CAMERA_SET_EV: u32 = 0x62AF_F0B8;
    pub const CAMERA_SET_EFFECT: u32 = 0xE9D2_CFB1;
    pub const CAMERA_SET_EXPOSURE_CEILING: u32 = 0x04F3_4BEE;
    pub const CAMERA_SET_GAIN: u32 = 0xE65C_FE86;
    pub const CAMERA_SET_ISO: u32 = 0x3CF6_30A1;
    pub const CAMERA_SET_IMAGE_QUALITY: u32 = 0x75C4_300B;
    pub const CAMERA_SET_NIGHTMODE: u32 = 0x3F26_233E;
    pub const CAMERA_SET_NOISE_REDUCTION: u32 = 0xF9B7_9556;
    pub const CAMERA_SET_SATURATION: u32 = 0xF9F7_CA3D;
    pub const CAMERA_SET_SHARPNESS: u32 = 0xD1A5_BB0B;
    pub const CAMERA_SET_SHARPNESS_OFF: u32 = 0x4B54_05C8;
    pub const CAMERA_SET_ZOOM: u32 = 0xF746_4216;
    // SceLibLocation: the positioning service, backed by the HOST's own location
    // provider (see `vita::location`) - real in the browser, absent on a bare desktop.
    // Prototypes: `psp2/location.h`; NIDs: `db/360/SceLibLocation.yml`.
    // The CALLBACK entry points (Start/StopLocationCallback, Start/StopHeadingCallback)
    // and SetGpsEmulationFile are deliberately absent - see the module docs.
    pub const LOCATION_OPEN: u32 = 0xDD27_1661;
    pub const LOCATION_CLOSE: u32 = 0x14FE_76E8;
    pub const LOCATION_REOPEN: u32 = 0xB1F5_5065;
    pub const LOCATION_GET_METHOD: u32 = 0x188C_E004;
    pub const LOCATION_CONFIRM: u32 = 0xC895_E567;
    pub const LOCATION_CONFIRM_GET_STATUS: u32 = 0x730F_F842;
    pub const LOCATION_CONFIRM_GET_RESULT: u32 = 0xFF01_6C13;
    pub const LOCATION_CONFIRM_ABORT: u32 = 0xE3CB_F875;
    pub const LOCATION_GET_LOCATION: u32 = 0x15BC_27C8;
    pub const LOCATION_GET_LOCATION_WITH_TIMEOUT: u32 = 0x16F4_1ED0;
    pub const LOCATION_CANCEL_GET_LOCATION: u32 = 0x7150_3251;
    pub const LOCATION_GET_HEADING: u32 = 0x4E9E_5ED9;
    pub const LOCATION_GET_PERMISSION: u32 = 0x4826_22C6;
    pub const LOCATION_DENY_APPLICATION: u32 = 0x8AAF_3FBD;
    // LOCATION_INIT is declared further down, with the device-service inits it was
    // first grouped with. It keeps its original home so this block stays additive.
    pub const LOCATION_TERM: u32 = 0x1E80_199A;
    pub const LOCATION_SET_THREAD_PARAMETER: u32 = 0xAA02_6B53;
    // SceJpegEnc: the hardware JPEG encoder. Setup only - see `vita::jpegenc` for why
    // Encode/Csc are deliberately left unimplemented. Prototypes: `psp2/jpegenc.h`.
    pub const JPEGENC_GET_CONTEXT_SIZE: u32 = 0x2B55_844D;
    pub const JPEGENC_INIT: u32 = 0x88DA_92B4;
    /// `sceJpegEncoderInitWithParam(context, const SceJpegEncoderInitParam *)` - `Init` with its
    /// arguments in a 0x1C-byte struct.
    pub const JPEGENC_INIT_WITH_PARAM: u32 = 0x2E8F_E45D;
    /// `sceJpegEncoderSetHeaderMode(context, int mode)`.
    pub const JPEGENC_SET_HEADER_MODE: u32 = 0x2F58_B12C;
    pub const JPEGENC_END: u32 = 0xC87A_A849;
    pub const JPEGENC_SET_OUTPUT_ADDR: u32 = 0x25D5_2D97;
    pub const JPEGENC_SET_COMPRESSION_RATIO: u32 = 0xB2B8_28EC;
    pub const JPEGENC_SET_VALID_REGION: u32 = 0x9511_F3BC;
    pub const JPEGENC_CSC: u32 = 0x824A_7D4F;
    pub const JPEGENC_ENCODE: u32 = 0xC60D_E94C;
    // SceJpeg: MJPEG decoder lifecycle only - see `vita::jpeg`.
    pub const JPEG_INIT_MJPEG: u32 = 0xB030_773B;
    pub const JPEG_INIT_MJPEG_WITH_PARAM: u32 = 0x5181_63A7;
    pub const JPEG_FINISH_MJPEG: u32 = 0x6284_2598;
    /// `sceJpegGetOutputInfo(jpegData, jpegSize, format, mode, out)`. The DECODE half of
    /// SceJpegUser: prototypes from vitasdk `psp2/jpeg.h`, NIDs from the henkaku wiki's
    /// `SceAvcodecUser` export list. See `vita::jpeg`.
    pub const JPEG_GET_OUTPUT_INFO: u32 = 0x353B_A9B0;
    /// `sceJpegDecodeMJpegYCbCr(jpegData, jpegSize, mode, out, outSize, work, workSize)`.
    pub const JPEG_DECODE_MJPEG_YCBCR: u32 = 0x2A76_9BD8;
    /// `sceJpegMJpegCsc(rgba, yuv, yuvSize, imageWidth, format, sampling)`.
    pub const JPEG_MJPEG_CSC: u32 = 0xC238_0E3A;
    /// `sceJpegCsc(...)`: the non-MJpeg twin, with no published prototype - see `vita::jpeg`.
    pub const JPEG_CSC: u32 = 0x6263_AEC2;
    /// `sceJpegDecodeMJpeg(jpeg, jpegSize, rgba, rgbaSize, mode, temp, tempSize, coef,
    /// coefSize)`: straight to RGBA. No local prototype - read from its call site; see
    /// `vita::jpeg::decode_mjpeg`.
    pub const JPEG_DECODE_MJPEG: u32 = 0x6215_B095;
    // SceSystemGesture: gesture recognition layered on top of the touch panels. The NID
    // db names these; vitasdk ships no header for the library, so the prototypes and
    // layouts come from the clean-room fact sheet (a third-party declaration of the SDK's
    // public types, cross-checked against the calling titles' own code) - see
    // `vita::gesture`.
    pub const SYSTEM_GESTURE_INIT_PRIMITIVE_TOUCH_RECOGNIZER: u32 = 0x6078_A08B;
    pub const SYSTEM_GESTURE_FINALIZE_PRIMITIVE_TOUCH_RECOGNIZER: u32 = 0xB387_5104;
    pub const SYSTEM_GESTURE_RESET_PRIMITIVE_TOUCH_RECOGNIZER: u32 = 0xFD5A_6504;
    pub const SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENTS: u32 = 0xC750_D3DA;
    pub const SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENTS_COUNT: u32 = 0xBAB8_ECCB;
    pub const SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENT_BY_INDEX: u32 = 0xE057_7765;
    pub const SYSTEM_GESTURE_UPDATE_PRIMITIVE_TOUCH_RECOGNIZER: u32 = 0xDF4C_665A;
    pub const SYSTEM_GESTURE_CREATE_TOUCH_RECOGNIZER: u32 = 0xC336_7370;
    pub const SYSTEM_GESTURE_UPDATE_TOUCH_RECOGNIZER: u32 = 0x851F_B144;
    pub const SYSTEM_GESTURE_GET_TOUCH_EVENTS_COUNT: u32 = 0x13AD_2218;
    pub const SYSTEM_GESTURE_GET_TOUCH_EVENT_BY_INDEX: u32 = 0x7472_4147;
    pub const SYSTEM_GESTURE_GET_TOUCH_RECOGNIZER_INFORMATION: u32 = 0xF0DB_1AE5;
    pub const SYSTEM_GESTURE_RESET_TOUCH_RECOGNIZER: u32 = 0x0D94_1B90;
    pub const SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENT_BY_PRIMITIVE_ID: u32 = 0x4805_64C9;
    // SceSysmodule load: off-console the requested module is already linked in, so a
    // load request just reports success.
    pub const SYSMODULE_LOAD_MODULE: u32 = 0x79A0_160A;
    // SceAppUtil: fetch a system-parameter string (e.g. the account username).
    pub const APPUTIL_SYSTEM_PARAM_GET_STRING: u32 = 0x6E6A_A267;
    // SceScreenShot: the OS screenshot feature (enable/disable + overlay/param). Off
    // console there is nothing to capture, so each call succeeds with no effect.
    pub const SCREENSHOT_DISABLE: u32 = 0x50AE_9FF9;
    pub const SCREENSHOT_ENABLE: u32 = 0x76E6_74D1;
    pub const SCREENSHOT_SET_PARAM: u32 = 0x05DB_59C7;
    pub const SCREENSHOT_SET_OVERLAY_IMAGE: u32 = 0x7061_665B;
    // SceNpTrophy: a title's trophy set is its OWN shipped data (`sce_sys/trophy/
    // <NPCOMMID>/TROPHY.TRP`), so every query reports it faithfully; only the unlock
    // ledger is console state, and off-console it starts empty and grows during the run.
    pub const NP_TROPHY_INIT: u32 = 0x3451_6838;
    pub const NP_TROPHY_TERM: u32 = 0xBFE0_F28F;
    pub const NP_TROPHY_CREATE_CONTEXT: u32 = 0xC49F_D33F;
    pub const NP_TROPHY_DESTROY_CONTEXT: u32 = 0x56F5_CBA5;
    pub const NP_TROPHY_CREATE_HANDLE: u32 = 0x4EBC_6977;
    pub const NP_TROPHY_DESTROY_HANDLE: u32 = 0xFF14_2071;
    pub const NP_TROPHY_ABORT_HANDLE: u32 = 0xD55C_6F4C;
    pub const NP_TROPHY_GET_GAME_INFO: u32 = 0xBA2B_7F2A;
    pub const NP_TROPHY_GET_GAME_ICON: u32 = 0xFE38_2529;
    pub const NP_TROPHY_GET_GROUP_INFO: u32 = 0x087B_0535;
    pub const NP_TROPHY_GET_GROUP_ICON: u32 = 0x1B8C_3192;
    pub const NP_TROPHY_GET_TROPHY_INFO: u32 = 0xA4AD_DD91;
    pub const NP_TROPHY_GET_TROPHY_ICON: u32 = 0x94BA_B8D0;
    pub const NP_TROPHY_GET_TROPHY_UNLOCK_STATE: u32 = 0xC8D2_A4DE;
    pub const NP_TROPHY_UNLOCK_TROPHY: u32 = 0xB397_AA24;
    // SceNp* subsystem inits with no backing service off-console: succeed so the
    // title proceeds (SceNpActivity/SceNpCommon-auth/SceNpUtility-lookup/SceNpTus).
    pub const NP_ACTIVITY_INIT: u32 = 0xE0FF_EE97;
    pub const NP_AUTH_INIT: u32 = 0x441D_8B4E;
    pub const NP_LOOKUP_INIT: u32 = 0x9246_A673;
    pub const NP_TUS_INIT: u32 = 0xB214_1F8D;
    // SceNpMessage: in-game messaging subsystem init (succeeds offline; no messages then).
    pub const NP_MESSAGE_INIT_WITH_PARAM: u32 = 0x26AF_5306;
    // SceNpMessage: subsystem teardown (the title tears messaging down after its offline
    // sync fails); a cleanup call that just succeeds.
    pub const NP_MESSAGE_TERM: u32 = 0x3802_30A1;
    // Subsystem TEARDOWN across the online stack. A title that finds itself offline
    // unwinds everything it brought up, so these arrive in a burst. Terminating a
    // subsystem that has no backing service genuinely succeeds - there is nothing to
    // fail - and the same goes for unregistering a callback that never fired and for
    // deleting a title context that only ever held local bookkeeping.
    pub const NP_TERM: u32 = 0x19E4_0AE1;
    pub const NP_UNREGISTER_SERVICE_STATE_CALLBACK: u32 = 0xD9E6_E56C;
    pub const NP_BASIC_TERM: u32 = 0x389B_CB3B;
    pub const NP_ACTIVITY_TERM: u32 = 0x9EA4_901F;
    pub const NP_AUTH_TERM: u32 = 0x6093_B689;
    pub const NP_LOOKUP_TERM: u32 = 0x0158_B61B;
    pub const NP_LOOKUP_DELETE_TITLE_CTX: u32 = 0x33B6_4699;
    pub const NP_TUS_TERM: u32 = 0x7EDC_33B3;
    pub const NP_TUS_DELETE_TITLE_CTX: u32 = 0xD53D_3692;
    pub const NP_SCORE_DELETE_TITLE_CTX: u32 = 0xF52E_A88A;
    pub const NP_MATCHING2_INIT: u32 = 0xEBB1_FE74;
    pub const NP_MATCHING2_TERM: u32 = 0x0124_641C;
    // The rest of SceNpMatching2 - the lobby/room surface. Every one of these needs a
    // matching-server SESSION, which starts at `CreateContext`; see the dispatch group.
    pub const NP_MATCHING2_CREATE_CONTEXT: u32 = 0xADF5_78E1;
    pub const NP_MATCHING2_DESTROY_CONTEXT: u32 = 0x368A_A759;
    pub const NP_MATCHING2_CONTEXT_START: u32 = 0xBB2E_7559;
    pub const NP_MATCHING2_CONTEXT_STOP: u32 = 0x5064_54DE;
    pub const NP_MATCHING2_ABORT_CONTEXT_START: u32 = 0xF284_7E3B;
    pub const NP_MATCHING2_REGISTER_CONTEXT_CALLBACK: u32 = 0xF9E3_5566;
    pub const NP_MATCHING2_REGISTER_ROOM_EVENT_CALLBACK: u32 = 0xF486_991B;
    pub const NP_MATCHING2_REGISTER_ROOM_MESSAGE_CALLBACK: u32 = 0xFA51_949B;
    pub const NP_MATCHING2_SET_DEFAULT_REQUEST_OPT_PARAM: u32 = 0xF3A4_3C50;
    pub const NP_MATCHING2_GET_SERVER_LOCAL: u32 = 0x65C0_FEED;
    pub const NP_MATCHING2_GET_WORLD_INFO_LIST: u32 = 0xC086_B560;
    pub const NP_MATCHING2_SEARCH_ROOM: u32 = 0xD48B_AF13;
    pub const NP_MATCHING2_CREATE_JOIN_ROOM: u32 = 0x818A_9499;
    pub const NP_MATCHING2_JOIN_ROOM: u32 = 0x33F7_D5AE;
    pub const NP_MATCHING2_SEND_ROOM_MESSAGE: u32 = 0x7B90_8D99;
    // The rest of the room surface, and signaling: each names a context (and most a room
    // or a member) that only a signed-in account could have created.
    pub const NP_MATCHING2_LEAVE_ROOM: u32 = 0xC8B0_C9EE;
    pub const NP_MATCHING2_GRANT_ROOM_OWNER: u32 = 0x8645_8025;
    pub const NP_MATCHING2_KICKOUT_ROOM_MEMBER: u32 = 0xA802_1394;
    pub const NP_MATCHING2_GET_ROOM_DATA_EXTERNAL_LIST: u32 = 0x5BE8_B86F;
    pub const NP_MATCHING2_SET_ROOM_DATA_EXTERNAL: u32 = 0x8F88_AC7E;
    pub const NP_MATCHING2_SET_ROOM_DATA_INTERNAL: u32 = 0x9478_4A8C;
    pub const NP_MATCHING2_SET_ROOM_MEMBER_DATA_INTERNAL: u32 = 0xD309_6C55;
    pub const NP_MATCHING2_REGISTER_SIGNALING_CALLBACK: u32 = 0x1C60_BC5B;
    pub const NP_MATCHING2_SIGNALING_GET_CONNECTION_STATUS: u32 = 0x4E4C_55BD;
    pub const NP_MATCHING2_SIGNALING_GET_CONNECTION_INFO: u32 = 0x2059_8618;
    /// `sceNpMatching2SignalingGetLocalNetInfo`: this console's own addresses as signaling
    /// sees them - needs no context, only a network.
    pub const NP_MATCHING2_SIGNALING_GET_LOCAL_NET_INFO: u32 = 0x7931_0806;
    /// `sceNpMatching2GetMemoryInfo`: the pool `sceNpMatching2Init` was handed.
    pub const NP_MATCHING2_GET_MEMORY_INFO: u32 = 0x7BD3_9E50;
    // SceNpTus: the title-user-storage request surface, beside `NP_TUS_CREATE_REQUEST`.
    pub const NP_TUS_CREATE_TITLE_CTX: u32 = 0xF1D9_529E;
    pub const NP_TUS_GET_DATA_ASYNC: u32 = 0x883A_C44A;
    pub const NP_TUS_SET_DATA_ASYNC: u32 = 0x9FAB_A1E5;
    pub const NP_TUS_POLL_ASYNC: u32 = 0xC003_C588;
    pub const NP_TUS_DELETE_REQUEST: u32 = 0xB46B_5D7F;
    pub const NP_TUS_ABORT_REQUEST: u32 = 0x2C5F_1162;
    // SceNpScore: the leaderboard request surface, on top of the title context that
    // `NP_SCORE_CREATE_TITLE_CTX` already reports signed out.
    pub const NP_SCORE_CREATE_REQUEST: u32 = 0xD30D_1993;
    pub const NP_SCORE_DELETE_REQUEST: u32 = 0xFFF2_4BB1;
    /// `sceNpScoreAbortRequest(reqId)`: cancel a request's outstanding operation.
    pub const NP_SCORE_ABORT_REQUEST: u32 = 0xA7E9_3CE1;
    pub const NP_SCORE_RECORD_SCORE: u32 = 0x320C_0277;
    pub const NP_SCORE_RECORD_SCORE_ASYNC: u32 = 0x24B0_9634;
    pub const NP_SCORE_GET_RANKING_BY_RANGE: u32 = 0x427D_3412;
    pub const NP_SCORE_GET_RANKING_BY_RANGE_ASYNC: u32 = 0xC45E_3FCD;
    pub const NP_SCORE_GET_RANKING_BY_NP_ID: u32 = 0xBAE5_5B34;
    pub const NP_SCORE_GET_RANKING_BY_NP_ID_ASYNC: u32 = 0x45CD_1D00;
    pub const NP_SCORE_POLL_ASYNC: u32 = 0x9F2A_7AC9;
    pub const HTTP_TERM: u32 = 0xC907_6666;
    pub const SSL_TERM: u32 = 0x03CE_6E3A;
    pub const NET_TERM: u32 = 0xEA3C_C286;
    pub const NET_CTL_TERM: u32 = 0xCD18_8648;
    pub const NET_CTL_INET_UNREGISTER_CALLBACK: u32 = 0xD0C3_BF3F;
    pub const NETCTL_ADHOC_UNREGISTER_CALLBACK: u32 = 0xA447_1E10;
    pub const SYSMODULE_UNLOAD_MODULE: u32 = 0x31D8_7805;
    pub const APPUTIL_SHUTDOWN: u32 = 0xB220_B00B;
    // SceNpCommerce2: PS Store commerce subsystem init (succeeds offline; no store then).
    pub const NP_COMMERCE2_INIT: u32 = 0xC73F_209A;
    // SceNpSnsFacebook: social-network integration; the library init succeeds offline
    // (no online SNS features are then available, and the title stays on its offline path).
    pub const NP_SNS_FACEBOOK_INIT: u32 = 0x8055_7AA0;
    // SceLibLocation / SceMotion / SceNetCtl(adhoc) / ScePower: device-service inits
    // and config that succeed with a neutral/offline result.
    pub const LOCATION_INIT: u32 = 0x09C4_F674;
    pub const MOTION_START_SAMPLING: u32 = 0x2803_4AC9;
    pub const NETCTL_ADHOC_REGISTER_CALLBACK: u32 = 0xFFA9_D594;
    pub const NETCTL_ADHOC_GET_IN_ADDR: u32 = 0x7118_C99D;
    pub const NETCTL_ADHOC_GET_STATE: u32 = 0x0961_A561;
    /// `sceNetCtlAdhocGetPeerList`: EMPTY offline, which is a real console state.
    pub const NETCTL_ADHOC_GET_PEER_LIST: u32 = 0x7758_6C59;
    /// `sceMotionMagnetometerOn`: enable magnetometer sampling. Accepted like
    /// `MOTION_START_SAMPLING` - see the group it dispatches with.
    pub const MOTION_MAGNETOMETER_ON: u32 = 0x122A_79F8;
    pub const MOTION_MAGNETOMETER_OFF: u32 = 0xC1A7_395A;
    pub const MOTION_GET_MAGNETOMETER_STATE: u32 = 0x3D48_13AE;
    pub const MOTION_GET_SENSOR_STATE: u32 = 0x47D6_79EA;
    pub const MOTION_RESET: u32 = 0x0FD2_CDA2;
    pub const MOTION_STOP_SAMPLING: u32 = 0xAF32_CB1D;
    pub const NETCTL_ADHOC_DISCONNECT: u32 = 0xED43_B79A;
    // SceNetAdhocMatching: peer discovery over the ad-hoc radio. Modelled as a radio that
    // is present and finds NOBODY - see `vita::net`, and `NETCTL_ADHOC_GET_PEER_LIST`,
    // which already reports an empty peer list for the same reason.
    pub const ADHOC_MATCHING_INIT: u32 = 0x8E0E_0EAE;
    pub const ADHOC_MATCHING_CREATE: u32 = 0x7BAD_7EA2;
    pub const ADHOC_MATCHING_START: u32 = 0xF13E_17BE;
    pub const ADHOC_MATCHING_STOP: u32 = 0x63AB_B632;
    pub const ADHOC_MATCHING_DELETE: u32 = 0x7BCD_D889;
    pub const ADHOC_MATCHING_SELECT_TARGET: u32 = 0x9A6B_1D0F;
    pub const POWER_SET_CONFIGURATION_MODE: u32 = 0x3CE1_87B6;
    // ScePower clock control: homebrew sets the four clocks at start and may read
    // them back, so each setter is HELD and each getter reads the held value.
    pub const POWER_SET_ARM_CLOCK: u32 = 0x74DB_5AE5;
    pub const POWER_SET_BUS_CLOCK: u32 = 0xB8D7_B3FB;
    pub const POWER_SET_GPU_CLOCK: u32 = 0x717D_B06C;
    pub const POWER_SET_GPU_XBAR_CLOCK: u32 = 0xA773_9DBE;
    pub const POWER_GET_ARM_CLOCK: u32 = 0xABC6_F88F;
    pub const POWER_GET_BUS_CLOCK: u32 = 0x478F_E6F5;
    pub const POWER_GET_GPU_CLOCK: u32 = 0x1B04_A1D6;
    pub const POWER_GET_GPU_XBAR_CLOCK: u32 = 0x0A75_0DEE;
    pub const POWER_IS_POWER_ONLINE: u32 = 0x8744_0F5E;
    pub const POWER_IS_BATTERY_EXIST: u32 = 0x0AFD_0D8B;
    pub const POWER_IS_BATTERY_CHARGING: u32 = 0x1E49_0401;
    pub const POWER_IS_LOW_BATTERY: u32 = 0xD307_5926;
    pub const POWER_IS_SUSPEND_REQUIRED: u32 = 0x78A1_A796;
    pub const POWER_GET_BATTERY_LIFE_PERCENT: u32 = 0x2085_D15D;
    pub const POWER_SET_USING_WIRELESS: u32 = 0x4D69_5C1F;
    pub const POWER_GET_USING_WIRELESS: u32 = 0xD541_FF03;
    // SceCommonDialog: shared config for the dialog families, plus the trophy-setup
    // dialog's result read.
    pub const COMMON_DIALOG_SET_CONFIG_PARAM: u32 = 0xBECD_35C8;
    pub const COMMON_DIALOG_IS_RUNNING: u32 = 0x043A_353E;
    /// An UNNAMED SceCommonDialog family (`0xE537_816C`): five exports present in the NID
    /// databases only as `SceCommonDialog_<nid>`. The roles are read off a title's call sites
    /// - see `services::DialogFamily::UnnamedTerms`.
    pub const COMMON_DIALOG_UNNAMED_TERMS_INIT: u32 = 0x3362_6E2C;
    pub const COMMON_DIALOG_UNNAMED_TERMS_GET_STATUS: u32 = 0xB7D4_C911;
    pub const COMMON_DIALOG_UNNAMED_TERMS_GET_RESULT: u32 = 0xD185_8A78;
    pub const COMMON_DIALOG_UNNAMED_TERMS_TERM: u32 = 0xBEBA_EF25;
    pub const COMMON_DIALOG_UNNAMED_TERMS_ABORT: u32 = 0xB55C_F0E3;
    pub const NP_TROPHY_SETUP_DIALOG_GET_RESULT: u32 = 0xE370_69D5;
    /// SceMp4: opening a movie container. Names and NIDs are facts from the henkaku
    /// wiki's `SceMp4` page (the vitasdk NID db has no entry for this library).
    pub const MP4_OPEN_FILE: u32 = 0x0547_4AF0;
    /// SceMp4: begin streaming the opened file. A title that ignores a failed
    /// [`MP4_OPEN_FILE`] reaches this anyway, so it needs its own honest failure.
    pub const MP4_START_FILE_STREAMING: u32 = 0x30E4_9E4D;
    /// SceMp4: release the streaming session opened above.
    pub const MP4_CLOSE_FILE: u32 = 0x9206_23C8;
    /// SceMp4, unnamed on the henkaku wiki's 3.60 NID list. Its ROLE is recovered from
    /// the one call site: the title's movie teardown calls
    /// `sceMp4CloseFile(handle)` and then this, as `f(handle, &unit)` over the same unit
    /// struct its `GetNextUnit` family fills, before freeing its own two buffers. That is
    /// a buffer release - the 0.945 name list has a `sceMp4ReleaseBuffer` with no 3.60 NID
    /// beside it, which fits, but the mapping is inference so the constant is named by NID.
    pub const MP4_RELEASE_BUFFER_7B4832FE: u32 = 0x7B48_32FE;
    /// SceMp4, unnamed on the henkaku wiki's 3.60 NID list. ROLE recovered from its one
    /// call site: the caller zeroes a 0x158-byte struct, passes it as the third argument,
    /// and branches on the first two words - it is the FRAME FETCH. See
    /// `vita::video::mp4_get_next_unit` for the field map and what in it is inferred.
    pub const MP4_GET_NEXT_UNIT_8BE0E3D3: u32 = 0x8BE0_E3D3;
    /// The same function under the NID a fighting title links - the henkaku wiki names it
    /// `sceMp4GetStreamInfo` - and that title's consumer copies the result field for field
    /// exactly as the first title's does (+0x08/+0x0c -> +0x60/+0x64, +0x30 -> +0x78, the
    /// halfwords to +0x6e/+0x70, the bytes to +0x6c/+0x6d, +0x20 -> +0x20).
    pub const MP4_GET_STREAM_INFO: u32 = 0xD5B2_6179;
    /// Unnamed; read as stop-streaming - see `vita::video::mp4_stop_file_streaming`.
    pub const MP4_STOP_FILE_STREAMING_C05DFF01: u32 = 0xC05D_FF01;
    /// SceMp4, unnamed on the henkaku wiki's 3.60 NID list, but the 0.945 NAME list has a
    /// `sceMp4EnableStream` with no 3.60 NID beside it and the call sites fit it exactly:
    /// two one-line thunks that differ only in a trailing `1` and `0` over
    /// `f(handle, stream, flag)`.
    pub const MP4_ENABLE_STREAM_609E57AD: u32 = 0x609E_57AD;
    /// SceMp4 trick play and seeking - see `vita::video::mp4_get_sync_unit` and
    /// `mp4_jump_pts`.
    pub const MP4_GET_NEXT_SYNC_UNIT: u32 = 0x32A1_5788;
    pub const MP4_GET_PREV_SYNC_UNIT: u32 = 0x40C6_4DC0;
    pub const MP4_JUMP_PTS: u32 = 0x9667_6BA0;
    pub const MP4_PTS_TO_TIME: u32 = 0xA7C0_9746;
    pub const MP4_TIME_TO_PTS: u32 = 0x6B69_F900;
    pub const MP4_FLUSH_FILE_READER: u32 = 0xD287_1F1C;
    /// Unnamed; the counterpart of [`MP4_FLUSH_FILE_READER`] - see
    /// `vita::video::mp4_resume_file_reader`.
    pub const MP4_RESUME_FILE_READER_CB91CEBC: u32 = 0xCB91_CEBC;
    pub const MP4_SET_AVAILABLE_BW: u32 = 0x94E1_305D;
    pub const MP4_GET_AVAILABLE_BW: u32 = 0xEFE2_99C9;
    /// Unnamed, arguments past the handle unknown - see `vita::video::mp4_a870587f`.
    pub const MP4_A870587F: u32 = 0xA870_587F;
    /// SceMp4, unnamed on the henkaku wiki's 3.60 NID list. The 0.945 NAME list has a
    /// `sceMp4Reset` with no 3.60 NID beside it, and the call site fits: the demux thread
    /// logs "Looping back to start of the file", calls this, and asks for the next unit
    /// again - so it rewinds the stream.
    pub const MP4_RESET_40351E1A: u32 = 0x4035_1E1A;
    /// SceMp4. Names and NIDs for these come from the henkaku wiki's `SceMp4` page.
    pub const MP4_GET_NEXT_UNIT: u32 = 0x20A0_1112;
    pub const MP4_GET_NEXT_UNIT_DATA: u32 = 0xD092_A066;
    /// An unnamed SceNearUtil export the title imports ("near" is the offline-social
    /// app; present in no vita-headers revision). Serviced as an offline success.
    pub const NEAR_UTIL_UNKNOWN_A412E9CA: u32 = 0xA412_E9CA;
    /// Another unnamed SceNearUtil export (an action title's near thread). Eight arguments; the
    /// caller tests the result `> 0` and skips its handling otherwise - a count of near
    /// results - so the offline answer is 0: nothing nearby.
    pub const NEAR_UTIL_UNKNOWN_49A97D5F: u32 = 0x49A9_7D5F;
    /// The REST of the unnamed SceNearUtil surface that title imports (13 in all, every call site
    /// in one component, 0x81282162..0x81283870). The readable sites treat 0 / an untouched
    /// out-parameter as "nothing": a status tested `== 1`, a loop that continues on non-zero, a
    /// count tested `> 0`. With no Near peers anywhere, that IS the offline answer - the same
    /// one [`NEAR_UTIL_UNKNOWN_A412E9CA`] already gives.
    pub const NEAR_UTIL_UNKNOWN_1AA394BA: u32 = 0x1AA3_94BA;
    pub const NEAR_UTIL_UNKNOWN_1AE3EC1C: u32 = 0x1AE3_EC1C;
    pub const NEAR_UTIL_UNKNOWN_69EE6FB3: u32 = 0x69EE_6FB3;
    pub const NEAR_UTIL_UNKNOWN_76C4807C: u32 = 0x76C4_807C;
    pub const NEAR_UTIL_UNKNOWN_8095FDEF: u32 = 0x8095_FDEF;
    pub const NEAR_UTIL_UNKNOWN_88540CEC: u32 = 0x8854_0CEC;
    pub const NEAR_UTIL_UNKNOWN_9B3F2DCE: u32 = 0x9B3F_2DCE;
    pub const NEAR_UTIL_UNKNOWN_9FB9277B: u32 = 0x9FB9_277B;
    pub const NEAR_UTIL_UNKNOWN_BF2BBE1F: u32 = 0xBF2B_BE1F;
    pub const NEAR_UTIL_UNKNOWN_CA742B97: u32 = 0xCA74_2B97;
    pub const NEAR_UTIL_UNKNOWN_E608000B: u32 = 0xE608_000B;
    /// `sceRtcParseRFC3339(SceRtcTick *utc, const char *pszDateTime)`: the inverse of
    /// [`RTC_FORMAT_RFC3339_LOCAL_TIME`]. A real parse - see `vita::services::rtc_parse_rfc3339`.
    pub const RTC_PARSE_RFC3339: u32 = 0x2D18_AEEC;
    /// The by-EVENT-ID sibling of [`SYSTEM_GESTURE_GET_TOUCH_EVENT_BY_INDEX`].
    pub const SYSTEM_GESTURE_GET_TOUCH_EVENT_BY_EVENT_ID: u32 = 0x5570_B83E;
    /// The whole-buffer sibling of [`SYSTEM_GESTURE_GET_TOUCH_EVENT_BY_INDEX`].
    pub const SYSTEM_GESTURE_GET_TOUCH_EVENTS: u32 = 0x789D_867C;
    /// Move a recognizer's watched rectangle without recreating it.
    pub const SYSTEM_GESTURE_UPDATE_TOUCH_RECOGNIZER_RECTANGLE: u32 = 0xA9DB_29F6;
    /// `sceNetCtlGetNatInfo(SceNetCtlNatInfo *)`: the STUN-discovered NAT type. There is
    /// no link to run STUN over, so it reports NOT_CONNECTED like the rest of SceNetCtl.
    pub const NET_CTL_GET_NAT_INFO: u32 = 0x4DDD_6149;
    /// The rest of SceNetAdhocMatching's surface: teardown, and the two calls that name a
    /// PEER. See the dispatch group and `vita::net` - the radio works and nobody is there.
    pub const ADHOC_MATCHING_TERM: u32 = 0x6E19_5CD1;
    pub const ADHOC_MATCHING_CANCEL_TARGET: u32 = 0x04FF_010C;
    pub const ADHOC_MATCHING_SEND_DATA: u32 = 0x83C0_E435;
    /// The member list and the advertised "hello" payload. Registered with the rest of the
    /// family rather than left to hard-fail: their handlers exist for the same model
    /// (`vita::net`), and a family half-registered is a family whose behaviour depends on
    /// which call a title happens to reach first.
    pub const ADHOC_MATCHING_GET_MEMBERS: u32 = 0x85B2_3CEB;
    pub const ADHOC_MATCHING_SET_HELLO_OPT: u32 = 0x659D_4B04;
    /// `sceAppUtilStoreBrowse`: leave the game and open the PS Store app at a product.
    /// There is no store and no shell to switch to off-console.
    pub const APPUTIL_STORE_BROWSE: u32 = 0x85FA_94EE;
    /// `sceAppUtilBgdlGetStatus`: the state of background (PS Store) downloads for this title.
    /// There is no store off-console, so nothing is ever downloading.
    pub const APPUTIL_BGDL_GET_STATUS: u32 = 0x96F4_78D6;
    /// SceNpBasic: send a title-defined message to another player. Needs a PSN session.
    pub const NP_BASIC_SEND_IN_GAME_DATA_MESSAGE: u32 = 0x7A50_20A5;
    /// SceNpManager: the cached sign-in parameters of the local account. No account
    /// off-console, so this reports signed out like the rest of the identity surface.
    pub const NP_MANAGER_GET_CACHED_PARAM: u32 = 0x43DC_48A1;
    /// SceNpUtility: resolve an online id to an NP id, against the lookup service.
    pub const NP_LOOKUP_NP_ID_ASYNC: u32 = 0x5387_BABB;
    /// SceNpMessage: the paramless init (the `WithParam` spelling is
    /// [`NP_MESSAGE_INIT_WITH_PARAM`]), and the two calls that read a message's
    /// ATTACHMENT - of which there are none, there being no messages off-console.
    pub const NP_MESSAGE_INIT: u32 = 0x258D_A4AC;
    pub const NP_MESSAGE_GET_ATTACHED_DATA: u32 = 0x7E69_7F98;
    pub const NP_MESSAGE_SET_ATTACHED_DATA_USED_FLAG: u32 = 0xF533_A73A;
    /// `sceSaveDataDialogAbort`: dismiss a running save-data dialog from the title's side.
    pub const SAVEDATA_DIALOG_ABORT: u32 = 0x013E_7F74;
    /// The friend-list picker: a dialog family of its own (`DialogFamily::NpFriendList`).
    /// It lists PSN friends, of which there are none off-console, so it opens and closes
    /// with nothing chosen - the same shape as the NP profile card.
    pub const NP_FRIEND_LIST_DIALOG_INIT: u32 = 0x93FC_FEC6;
    pub const NP_FRIEND_LIST_DIALOG_GET_STATUS: u32 = 0x1FD5_D373;
    pub const NP_FRIEND_LIST_DIALOG_GET_RESULT: u32 = 0xD29F_E607;
    pub const NP_FRIEND_LIST_DIALOG_TERM: u32 = 0x4A88_0C6A;
    /// `sceNetCheckDialogGetPS3ConnectInfo`: the PS3 pairing details the net-check dialog
    /// collects. Nothing was paired, so it reports the dialog's own "no result" error.
    pub const NET_CHECK_DIALOG_GET_PS3_CONNECT_INFO: u32 = 0x3946_7634;
    // The rest of SceNpCommerce2 - the PS Store product surface. `NP_COMMERCE2_INIT` and
    // the context/session-request creations are already above; these are the teardown
    // calls (which genuinely succeed - nothing was created against a server), and the
    // product-info fetch and its accessors, every one of which needs the store.
    pub const NP_COMMERCE2_TERM: u32 = 0xB999_58AE;
    pub const NP_COMMERCE2_DESTROY_CTX: u32 = 0x6CD2_7BD0;
    pub const NP_COMMERCE2_DESTROY_REQ: u32 = 0xA446_4754;
    pub const NP_COMMERCE2_DESTROY_GET_PRODUCT_INFO_RESULT: u32 = 0xADF3_BD5B;
    pub const NP_COMMERCE2_INIT_GET_PRODUCT_INFO_RESULT: u32 = 0x118E_1C5E;
    pub const NP_COMMERCE2_INIT_GET_PRODUCT_INFO_LIST_RESULT: u32 = 0x2918_6E27;
    pub const NP_COMMERCE2_GET_SESSION_INFO: u32 = 0xF6F2_3623;
    pub const NP_COMMERCE2_GET_PRODUCT_INFO_CREATE_REQ: u32 = 0xB0AF_F6C9;
    pub const NP_COMMERCE2_GET_PRODUCT_INFO_START: u32 = 0xC594_ADC2;
    pub const NP_COMMERCE2_GET_PRODUCT_INFO_GET_RESULT: u32 = 0x3639_22BA;
    pub const NP_COMMERCE2_GET_PRODUCT_INFO_LIST_CREATE_REQ: u32 = 0xE81B_8BAD;
    pub const NP_COMMERCE2_GET_PRODUCT_INFO_LIST_START: u32 = 0x18BD_C4BD;
    pub const NP_COMMERCE2_GET_PRODUCT_INFO_LIST_GET_RESULT: u32 = 0x4DFB_CDD6;
    pub const NP_COMMERCE2_GET_GAME_PRODUCT_INFO: u32 = 0xA308_B496;
    pub const NP_COMMERCE2_GET_GAME_PRODUCT_INFO_FROM_GET_PRODUCT_INFO_LIST_RESULT: u32 =
        0x0550_C016;
    pub const NP_COMMERCE2_GET_GAME_SKU_INFO_FROM_GAME_PRODUCT_INFO: u32 = 0x3B7C_81A5;
    pub const NP_COMMERCE2_GET_PRICE: u32 = 0x88D2_36DF;
}

/// Lightweight synchronization (SceLibKernel LwMutex/LwCond): mutexes and condition
/// variables whose state lives in a caller-provided work area rather than a kernel
/// object. Bring-up model matches the heavyweight primitives - uncontended success
/// in the single-thread-of-control mode (see [`crate::vita::sync`]).
pub mod lwsync {
    pub const CREATE_LW_MUTEX: u32 = 0xDA6E_C8EF;
    pub const DELETE_LW_MUTEX: u32 = 0x244E_76D2;
    pub const LOCK_LW_MUTEX: u32 = 0x46E7_BE7B;
    pub const LOCK_LW_MUTEX_CB: u32 = 0x3148_C6B6;
    /// SceLibKernel's second export of the same call (Vita3K `sceKernelLockLwMutex_0`, which
    /// forwards to the one implementation). Imported by a 2011 fighting title at its first call.
    pub const LOCK_LW_MUTEX_0: u32 = 0xA781_9967;
    pub const TRY_LOCK_LW_MUTEX: u32 = 0xA6A2_C915;
    /// The old-SDK ("_16XX") import NID of the same call.
    pub const TRY_LOCK_LW_MUTEX_16XX: u32 = 0x9EF7_98C1;
    pub const UNLOCK_LW_MUTEX: u32 = 0x91FA_6614;
    pub const UNLOCK_LW_MUTEX2: u32 = 0x120A_FC8C;
    /// The unlock twin of [`LOCK_LW_MUTEX_0`] (Vita3K `sceKernelUnlockLwMutex_0`).
    pub const UNLOCK_LW_MUTEX_0: u32 = 0x499E_A781;
    pub const CREATE_LW_COND: u32 = 0x48C7_EAE6;
    pub const DELETE_LW_COND: u32 = 0x721F_6CB3;
    pub const WAIT_LW_COND: u32 = 0xE187_8282;
    pub const WAIT_LW_COND_CB: u32 = 0x8FA5_4B07;
    pub const SIGNAL_LW_COND: u32 = 0x3AC6_3B9A;
    pub const SIGNAL_LW_COND_ALL: u32 = 0xE524_1A0C;
    pub const SIGNAL_LW_COND_TO: u32 = 0xFC1A_48EB;
    pub const GET_LW_MUTEX_INFO: u32 = 0xF7D8_F1FC;
}

/// SceLibKernel's `sceKernelAtomic<Op><8|16|32>` family (psp2/kernel/cpu.h), all served by
/// `vita::libkernel::atomic`. The 64-bit members and `DecIfPositive` are not here - see there.
pub mod atomic {
    pub const ADD_AND_GET_16: u32 = 0x495C_52EC;
    pub const ADD_AND_GET_32: u32 = 0x2E84_A93B;
    pub const ADD_AND_GET_8: u32 = 0x8F7B_D940;
    pub const ADD_UNLESS_16: u32 = 0x1CF4_AA4B;
    pub const ADD_UNLESS_32: u32 = 0x4B33_FD3C;
    pub const ADD_UNLESS_8: u32 = 0x7FD9_4393;
    pub const AND_AND_GET_16: u32 = 0xF989_0F7E;
    pub const AND_AND_GET_32: u32 = 0x6709_D30C;
    pub const AND_AND_GET_8: u32 = 0x86B9_170F;
    pub const CLEAR_AND_GET_16: u32 = 0xCC36_B775;
    pub const CLEAR_AND_GET_32: u32 = 0x9DAA_0DE8;
    pub const CLEAR_AND_GET_8: u32 = 0x17B4_0010;
    pub const CLEAR_MASK_16: u32 = 0x5FE7_DFF8;
    pub const CLEAR_MASK_32: u32 = 0xE3DF_0CB3;
    pub const CLEAR_MASK_8: u32 = 0xD7D4_9E36;
    pub const COMPARE_AND_SET_16: u32 = 0xE8C0_1236;
    pub const COMPARE_AND_SET_32: u32 = 0x1124_A1D4;
    pub const COMPARE_AND_SET_8: u32 = 0x327D_B4C0;
    pub const GET_AND_ADD_16: u32 = 0x5674_DB0C;
    pub const GET_AND_ADD_32: u32 = 0x2611_CB0B;
    pub const GET_AND_ADD_8: u32 = 0x27A2_AAFA;
    pub const GET_AND_AND_16: u32 = 0x7A0C_B056;
    pub const GET_AND_AND_32: u32 = 0x0826_6595;
    pub const GET_AND_AND_8: u32 = 0x53DC_A02B;
    pub const GET_AND_CLEAR_16: u32 = 0x57CD_7E7D;
    pub const GET_AND_CLEAR_32: u32 = 0x0226_A017;
    pub const GET_AND_CLEAR_8: u32 = 0xA108_73A4;
    pub const GET_AND_OR_16: u32 = 0x31E4_9E73;
    pub const GET_AND_OR_32: u32 = 0x984A_D276;
    pub const GET_AND_OR_8: u32 = 0x107A_68DF;
    pub const GET_AND_SET_16: u32 = 0xF7B9_ADFC;
    pub const GET_AND_SET_32: u32 = 0x9B43_E667;
    pub const GET_AND_SET_8: u32 = 0x2672_EA0B;
    pub const GET_AND_SUB_16: u32 = 0xAC51_979C;
    pub const GET_AND_SUB_32: u32 = 0x115C_516F;
    pub const GET_AND_SUB_8: u32 = 0xCDF5_DF67;
    pub const GET_AND_XOR_16: u32 = 0x6E2D_0B9E;
    pub const GET_AND_XOR_32: u32 = 0x3873_9E2F;
    pub const GET_AND_XOR_8: u32 = 0x7350_B2DF;
    pub const OR_AND_GET_16: u32 = 0x8E24_8EBD;
    pub const OR_AND_GET_32: u32 = 0xC3B2_F7F8;
    pub const OR_AND_GET_8: u32 = 0x5169_3931;
    pub const SET_16: u32 = 0x450B_FECF;
    pub const SET_32: u32 = 0xB69D_A09B;
    pub const SET_8: u32 = 0xE960_FDA2;
    pub const SUB_AND_GET_16: u32 = 0xC26B_BBB1;
    pub const SUB_AND_GET_32: u32 = 0x01C9_CD92;
    pub const SUB_AND_GET_8: u32 = 0x99E1_796E;
    pub const XOR_AND_GET_16: u32 = 0x6F52_4195;
    pub const XOR_AND_GET_32: u32 = 0x4694_0704;
    pub const XOR_AND_GET_8: u32 = 0x634A_F062;
}

/// SceThreadmgr function NIDs: thread-manager primitives not wrapped in
/// SceLibKernel.
pub mod threadmgr {
    pub const DELAY_THREAD: u32 = 0x4B67_5D05;
    pub const DELETE_MSG_PIPE: u32 = 0xE78B_CCF7;
    pub const EXIT_DELETE_THREAD: u32 = 0x1D17_DECF;
    pub const DELETE_THREAD: u32 = 0x1BBD_E3D9;
    pub const EXIT_THREAD: u32 = 0x0C8A_38E1;
    pub const GET_PROCESS_ID: u32 = 0x9DCB_4B7A;
    pub const GET_THREAD_CURRENT_PRIORITY: u32 = 0x0141_4F0B;
    /// The same call as SceLibKernel exports it - a title imports whichever its SDK linked.
    pub const GET_THREAD_CURRENT_PRIORITY_LIBKERNEL: u32 = 0xC53A_9848;
    /// `sceKernelRegisterThreadEventHandler` (exported by SceLibKernel) and its inverse
    /// (by SceThreadmgr): a function the kernel calls on the thread a START or EXIT event
    /// is about. A C library registers one to free each ending thread's TLS.
    pub const REGISTER_THREAD_EVENT_HANDLER: u32 = 0x6D8C_0F13;
    pub const UNREGISTER_THREAD_EVENT_HANDLER: u32 = 0x2C8E_D6F0;
    /// CPU affinity: RECORDED, not obeyed - this scheduler interleaves on one baton, so
    /// there is no placement to honour. Kept so the getter agrees with the setter and with
    /// `sceKernelGetThreadInfo`. See `vita::threadmgr`.
    pub const CHANGE_THREAD_CPU_AFFINITY_MASK: u32 = 0x1512_9174;
    pub const GET_THREAD_CPU_AFFINITY_MASK: u32 = 0xF1AE_5654;
    /// `sceKernelCloseSema`: releases a semaphore id (same effect as DeleteSema in
    /// this model - the id becomes invalid). Routed to the shared delete handler.
    pub const CLOSE_SEMA: u32 = 0xA2D8_1F9E;
    /// `sceKernelCloseEventFlag`: releases an event-flag id, routed to the shared delete
    /// handler like `CLOSE_SEMA`.
    pub const CLOSE_EVENT_FLAG: u32 = 0x9A68_F547;
    /// `sceKernelChangeThreadVfpException`: sets which VFP/NEON floating-point
    /// exceptions trap for the calling thread. We compute IEEE arithmetic without
    /// trapping, so this only records intent; it never changes numeric results.
    pub const CHANGE_THREAD_VFP_EXCEPTION: u32 = 0xCC18_FBAE;
    pub const CHANGE_THREAD_PRIORITY: u32 = 0xBD01_39F2;
    pub const CHANGE_THREAD_PRIORITY2: u32 = 0xC5FF_CA61;
    /// SceLibKernel's `...Mask2`: the mask, with 0 ("default") answered as the user set.
    pub const GET_THREAD_CPU_AFFINITY_MASK2: u32 = 0x8C57_AC2A;
    /// `sceKernelDelayThreadCB`: the same timed sleep as `DELAY_THREAD`, at which the
    /// kernel also delivers the calling thread's pending callbacks.
    pub const DELAY_THREAD_CB: u32 = 0x9C01_80E1;
    pub const SEND_SIGNAL: u32 = 0xD4C3_67B2;
    /// `SceUID sceKernelOpenTimer(const char *name)`: resolve an EXISTING timer by the
    /// name it was created with. Not a create, the same way `OPEN_SEMA` is not.
    pub const OPEN_TIMER: u32 = 0xB6E2_86E7;
    /// `int sceKernelStartTimer(SceUID timerId)`: begin counting. A timer is created
    /// stopped, so a title that never calls this must read a count of zero.
    pub const START_TIMER: u32 = 0x4809_1E0C;
    /// `SceUInt64 sceKernelGetTimerTimeWide(SceUID timerId)`: the count in microseconds
    /// RETURNED as a 64-bit value in r0:r1, not written through a pointer. A football
    /// title reads its frame timer this way at boot.
    pub const GET_TIMER_TIME_WIDE: u32 = 0x3EFD_3165;
    /// `int sceKernelStopTimer(SceUID timerId)`: stop counting, banking what it counted.
    /// `int sceKernelDeleteTimer(SceUID timerId)`: release the uid.
    ///
    /// Both NIDs are the ones the SDK's own stubs emit, taken from
    /// `db/360/SceKernelThreadMgr.yml`. The henkaku wiki lists a DIFFERENT pair for the
    /// user-side spellings (`0x075B1329`, `0x746F3290`); linking a C conformance case
    /// against the real stubs is what caught it, and the wiki's are not what a title
    /// built with the SDK imports.
    pub const STOP_TIMER: u32 = 0x869E_9F20;
    pub const DELETE_TIMER: u32 = 0xAB1E_42C4;
    /// `int sceKernelCheckCallback(void)`: run the calling thread's pending callbacks.
    /// See `vita::threadmgr::check_callback` for why the honest answer here is "none
    /// were pending" rather than a stub.
    pub const CHECK_CALLBACK: u32 = 0xE53E_41F6;
    pub const CREATE_CALLBACK: u32 = 0xB19C_F7E9;
    pub const CLEAR_EVENT: u32 = 0x7B2A_4B28;
    pub const DELETE_CALLBACK: u32 = 0xD469_676B;
    pub const NOTIFY_CALLBACK: u32 = 0xA468_3592;
    pub const CANCEL_CALLBACK: u32 = 0x3074_1EF2;
    pub const GET_CALLBACK_COUNT: u32 = 0x0386_44D5;
}

/// SceVoice: voice chat. NIDs from `db/360/SceVoice.yml`; there is no published header
/// or wiki prototype for the library, so the shapes are read from the callsite - see
/// `vita::voice`, which models a console with no microphone and no session.
pub mod voice {
    pub const INIT: u32 = 0x805C_C20F;
    pub const END: u32 = 0xAC98_853E;
    pub const START: u32 = 0xB2ED_725B;
    pub const STOP: u32 = 0xC386_8DF6;
    pub const CREATE_PORT: u32 = 0xFA4E_57B1;
    pub const DELETE_PORT: u32 = 0xAE46_564D;
    pub const CONNECT_IPORT_TO_OPORT: u32 = 0x698B_DAAE;
    pub const DISCONNECT_IPORT_FROM_OPORT: u32 = 0x5F02_60F4;
    pub const WRITE_TO_IPORT: u32 = 0x0A22_EC0E;
    pub const READ_FROM_OPORT: u32 = 0x09E4_D18C;
    pub const GET_PORT_INFO: u32 = 0x5933_CCFB;
}

/// ScePvf: the Vita font library. A title creates a lib, configures em/resolution/
/// skew, and opens fonts. Handles are opaque; the surface is satisfied without a
/// glyph rasterizer (text is drawn through the captured GXM stream).
pub mod pvf {
    pub const NEW_LIB: u32 = 0x72E5_8672;
    pub const DONE_LIB: u32 = 0xE177_17EC;
    pub const SET_EM: u32 = 0xDFB6_77C5;
    pub const OPEN: u32 = 0xE354_34BB;
    pub const OPEN_USER_FILE: u32 = 0xD535_520F;
    /// `scePvfFindOptimumFont`: the system font closest to a requested style.
    pub const FIND_OPTIMUM_FONT: u32 = 0x2761_FEAC;
    /// `scePvfOpenUserMemory`: the same open from bytes the title already holds, which a
    /// path-based open cannot reach (a font unpacked from the title's own archive).
    pub const OPEN_USER_MEMORY: u32 = 0x9E65_E4ED;
    /// `scePvfClose`: drop a font handle and its cached glyphs.
    pub const CLOSE: u32 = 0xD282_C23C;
    pub const SET_RESOLUTION: u32 = 0xC444_4FB3;
    pub const SET_CHAR_SIZE: u32 = 0xF17A_DE4D;
    pub const SET_SKEW_VALUE: u32 = 0x3DD0_9BC9;
    pub const GET_FONT_INFO: u32 = 0xAB0C_7CF2;
    pub const GET_CHAR_INFO: u32 = 0xA88E_EDB0;
    pub const GET_CHAR_IMAGE_RECT: u32 = 0x6C1B_9CAF;
    pub const IS_ELEMENT: u32 = 0x9F01_8F25;
    pub const GET_CHAR_GLYPH_IMAGE: u32 = 0x37DA_496A;
    pub const PIXEL_TO_POINT_H: u32 = 0xF56B_5B9B;
    pub const PIXEL_TO_POINT_V: u32 = 0xCDA2_82D2;
}

/// File IO (SceIoFilemgr). Function NIDs span SceIofilemgr (read/write/close/
/// lseek32) and SceLibKernel (open/lseek/getstat/mkdir/remove); grouped by concept
/// here since dispatch is by func NID.
pub mod iofilemgr {
    pub const IO_OPEN: u32 = 0x6C60_AC61;
    pub const IO_CLOSE: u32 = 0xC70B_8886;
    pub const IO_READ: u32 = 0xFDB3_2293;
    pub const IO_WRITE: u32 = 0x34EF_D876;
    pub const IO_LSEEK: u32 = 0x99BA_173E;
    pub const IO_LSEEK32: u32 = 0x4925_2B9B;
    pub const IO_PREAD: u32 = 0x5231_5AD7;
    pub const IO_PWRITE: u32 = 0x8FFF_F5A8;
    pub const IO_GETSTAT: u32 = 0xBCA5_B623;
    pub const IO_GETSTAT_BY_FD: u32 = 0x57F8_CD25;
    pub const IO_CHSTAT_BY_FD: u32 = 0x6E90_3AB2;
    pub const IO_MKDIR: u32 = 0x9670_D39F;
    pub const IO_REMOVE: u32 = 0xE20E_D0F3;
    pub const IO_DOPEN: u32 = 0xA928_3DD0;
    pub const IO_DREAD: u32 = 0x9C8B_6624;
    pub const IO_DCLOSE: u32 = 0x422A_221A;
    pub const IO_SYNC_BY_FD: u32 = 0x1651_2F59;
}

/// Synchronization primitives (mutex, semaphore, event flag) and system time.
/// Function NIDs span SceLibKernel (the create/lock/wait wrappers) and
/// SceThreadmgr (unlock/signal/set/clear/delete); dispatch is by func NID, so
/// they are grouped by concept here rather than by module.
pub mod sync {
    pub const CREATE_MUTEX: u32 = 0xED53_334A;
    pub const LOCK_MUTEX: u32 = 0x1D8D_7945;
    /// `sceKernelLockMutexCB`: the same lock, additionally a callback-delivery point.
    /// A separate NID, so a title that links only this spelling must not hard-fail.
    pub const LOCK_MUTEX_CB: u32 = 0x2BDA_A524;
    pub const TRY_LOCK_MUTEX: u32 = 0x72FC_1F54;
    pub const UNLOCK_MUTEX: u32 = 0x1A37_2EC8;
    pub const DELETE_MUTEX: u32 = 0xCB78_710D;
    /// `sceKernelCloseMutex`: release this thread's REFERENCE to a mutex, as opposed to
    /// `DELETE_MUTEX`'s destruction of the object. This engine's mutexes are lightweight
    /// handles with no per-thread reference count to drop, so both are the same no-op
    /// teardown - and a title that only ever closes (never deletes) must not hard-fail.
    pub const CLOSE_MUTEX: u32 = 0x03E2_3AF6;
    pub const CREATE_SEMA: u32 = 0x1BD6_7366;
    /// `sceKernelCreateSema_16XX`: the pre-3.60 firmware NID for the same call the
    /// SDK later re-exported as `CREATE_SEMA`. Titles built against an older SDK
    /// import this one; it dispatches to the identical handler.
    pub const CREATE_SEMA_16XX: u32 = 0x297A_A2AE;
    /// Reader/writer locks: create and the two blocking locks are SceLibKernel wrappers, the
    /// rest SceThreadmgr.
    pub const CREATE_RW_LOCK: u32 = 0x8667_951D;
    pub const DELETE_RW_LOCK: u32 = 0xE736_49CA;
    pub const LOCK_READ_RW_LOCK: u32 = 0xFA67_0F0F;
    pub const LOCK_WRITE_RW_LOCK: u32 = 0x67A1_87BB;
    pub const TRY_LOCK_READ_RW_LOCK: u32 = 0xEFDD_A456;
    pub const TRY_LOCK_WRITE_RW_LOCK: u32 = 0x206C_BB66;
    pub const UNLOCK_READ_RW_LOCK: u32 = 0x3EF9_1145;
    pub const UNLOCK_WRITE_RW_LOCK: u32 = 0xB415_1397;
    /// `sceKernelOpenSema`: resolve an EXISTING openable semaphore by name. Not a
    /// create - two modules share one semaphore this way.
    pub const OPEN_SEMA: u32 = 0xCBE2_35C7;
    pub const WAIT_SEMA: u32 = 0x0C7B_834B;
    pub const SIGNAL_SEMA: u32 = 0xE6B7_61D1;
    pub const POLL_SEMA: u32 = 0x866E_F048;
    pub const DELETE_SEMA: u32 = 0xDB32_948A;
    /// `int sceKernelCancelSema(SceUID semaId, int setCount, int *numWaitThreads)`: reset
    /// the count (`setCount` < 0 means the initial count) and release every waiter with
    /// `SCE_KERNEL_ERROR_WAIT_CANCEL`.
    pub const CANCEL_SEMA: u32 = 0x66D6_BF05;
    /// The virtual timer family. A timer is a stopwatch the guest starts, stops and
    /// reads; the two spellings below are the SceLibKernel ones, and `SceThreadmgr`
    /// exports its own NIDs for `Open` and `Start` (see [`super::threadmgr`]).
    ///
    /// vitasdk publishes the NIDs but no header for these, so the prototypes come from
    /// the henkaku wiki's SceLibKernel/SceKernelThreadMgr pages:
    ///   `SceUID sceKernelCreateTimer(const char *name, SceUInt32 attr, const SceKernelTimerOptParam *opt)`
    ///   `int    sceKernelGetTimerTime(SceUID timerId, SceUInt64 *time)`
    pub const CREATE_TIMER: u32 = 0x2255_B2A5;
    pub const GET_TIMER_TIME: u32 = 0x381D_C300;
    pub const CREATE_EVENT_FLAG: u32 = 0x8516_D040;
    pub const SET_EVENT_FLAG: u32 = 0xEC94_DFF7;
    pub const WAIT_EVENT_FLAG: u32 = 0x83C0_E2AF;
    /// `sceKernelWaitEventFlagCB`: identical to `WAIT_EVENT_FLAG` but also pumps the
    /// calling thread's async callbacks while blocked. Same 5-arg signature; we have
    /// no user-callback delivery to pump, so it shares the plain wait handler - the
    /// crucial behaviour is that it actually BLOCKS until the bits are set (a stub
    /// that returns success immediately lets a thread race past the worker it waits on).
    pub const WAIT_EVENT_FLAG_CB: u32 = 0xE737_B1DF;
    /// `sceKernelPollEventFlag`: the non-blocking `WAIT_EVENT_FLAG`. Reports
    /// `SCE_KERNEL_ERROR_EVF_COND` instead of parking when the pattern does not satisfy.
    pub const POLL_EVENT_FLAG: u32 = 0x1FBB_0FE1;
    pub const CLEAR_EVENT_FLAG: u32 = 0x4CB8_7CA7;
    pub const DELETE_EVENT_FLAG: u32 = 0x5840_162C;

    // --- SIMPLE EVENTS: create/delete/set/wait are dispatched since a fighting title CALLS them and its
    // call sites pin the argument positions (see `vita::sync::create_simple_event`). The
    // history below is why the rest (open/close/poll/cancel) still are not. ---
    //
    // A simple event is the kernel's other bit-pattern primitive: an object holding a
    // pattern that `SET_EVENT` ORs into and `WAIT_EVENT` blocks on. It looks like the
    // event FLAG with a smaller API, and it was implemented that way and then REVERTED,
    // because the argument positions are a guess:
    //
    // * No allowed source on this machine publishes a prototype. The vitasdk headers have
    //   no `SimpleEvent` anywhere; the NID db carries names and NIDs and nothing else.
    // * A Vita event carries 64-bit USER DATA that `sceKernelSetEvent` sets and the wait
    //   reports, which - if real - puts a `pUserData` pointer where the obvious reading
    //   puts the TIMEOUT. Reading a timeout from a pointer that is actually user data
    //   parks a thread on a nonsense deadline: a HANG, which is the one failure mode this
    //   runtime must never produce silently.
    // * Nothing exercises it. One title imports all four and never calls one - an
    //   unimplemented NID is FATAL, and the title drives a full race - so there is no
    //   evidence to check a guess against and no benefit to offset the risk.
    //
    // **Leaving them unhandled is the fix, not the omission.** The unimplemented-NID path
    // is fatal AND dumps r0-r3, the first stack words and what each pointer-looking
    // argument points at - which is precisely the evidence a signature needs. The first
    // title that really calls one will print its own prototype.
    pub const CREATE_SIMPLE_EVENT: u32 = 0xE6DB_2494;
    pub const DELETE_SIMPLE_EVENT: u32 = 0x208C_FE28;
    pub const OPEN_SIMPLE_EVENT: u32 = 0x4E1E_4DF8;
    pub const CLOSE_SIMPLE_EVENT: u32 = 0xFEF4_CA53;
    pub const SET_EVENT: u32 = 0x3242_18CD;
    pub const WAIT_EVENT: u32 = 0x120F_03AF;
    pub const WAIT_EVENT_CB: u32 = 0xA049_0795;
    pub const POLL_EVENT: u32 = 0x241F_3634;
    pub const CANCEL_EVENT: u32 = 0x603A_B770;

    pub const GET_SYSTEM_TIME_WIDE: u32 = 0xF4EE_4FA9;
    // Condition variables (SceLibKernel create/wait + SceThreadmgr signal/delete).
    pub const CREATE_COND: u32 = 0x5057_2FDA;
    pub const WAIT_COND: u32 = 0xC88D_44AD;
    pub const SIGNAL_COND: u32 = 0x6ED2_E2DC;
    pub const SIGNAL_COND_ALL: u32 = 0xC2E7_AC22;
    pub const DELETE_COND: u32 = 0x879E_6EBD;
}

/// SceNgsUser: the NGS software synthesizer. A title creates a system, then racks
/// of voices, plays AT9/PCM sources through them, and pumps the mix each frame.
pub mod ngs {
    pub const SYSTEM_GET_REQUIRED_MEMORY_SIZE: u32 = 0x6CE8_B36F;
    pub const SYSTEM_INIT: u32 = 0xED14_CF4A;
    pub const SYSTEM_UPDATE: u32 = 0x684F_080C;
    pub const SYSTEM_RELEASE: u32 = 0x4A25_BEBC;
    pub const SYSTEM_SET_FLAGS: u32 = 0x64D8_0013;
    pub const RACK_GET_REQUIRED_MEMORY_SIZE: u32 = 0x4773_18C0;
    pub const RACK_INIT: u32 = 0x0A92_E4EC;
    pub const RACK_GET_VOICE_HANDLE: u32 = 0xFE1A_98E9;
    pub const VOICE_GET_STATE_DATA: u32 = 0xC9B8_C0B4;
    pub const VOICE_LOCK_PARAMS: u32 = 0xAB6B_EF8F;
    pub const VOICE_UNLOCK_PARAMS: u32 = 0x3D46_D8A7;
    pub const VOICE_PLAY: u32 = 0xFA0A_0F34;
    pub const VOICE_KEY_OFF: u32 = 0xBB13_373D;
    pub const VOICE_KILL: u32 = 0x0E29_1AAD;
    pub const VOICE_INIT: u32 = 0x1DDB_EBEB;
    pub const VOICE_GET_INFO: u32 = 0x5551_410D;
    pub const VOICE_GET_OUTPUT_PATCH: u32 = 0x01A5_2E3A;
    pub const RACK_RELEASE: u32 = 0xDD5C_A10B;
    pub const VOICE_DEF_GET_COMPRESSOR_BUSS: u32 = 0x0E0A_CB68;
    pub const VOICE_DEF_GET_DELAY_BUSS: u32 = 0x4D70_5E3E;
    pub const VOICE_DEF_GET_DISTORTION_BUSS: u32 = 0xAAD9_0DEB;
    pub const VOICE_PAUSE: u32 = 0xD778_6E99;
    pub const VOICE_RESUME: u32 = 0x54CF_B981;
    pub const VOICE_SET_FINISHED_CALLBACK: u32 = 0x17A6_F564;
    pub const VOICE_SET_MODULE_CALLBACK: u32 = 0x24E9_09A8;
    pub const VOICE_BYPASS_MODULE: u32 = 0x9AB8_7E71;
    pub const VOICE_GET_PARAMS_OUT_OF_RANGE: u32 = 0x4CBE_08F3;
    pub const VOICE_PATCH_SET_VOLUMES_MATRIX: u32 = 0xA0F5_402D;
    pub const VOICE_DEF_GET_SIMPLE_ATRAC9: u32 = 0x45CF_2A73;
    pub const VOICE_DEF_GET_MASTER_BUSS: u32 = 0x79A1_21D1;
    pub const VOICE_DEF_GET_REVERB_BUSS: u32 = 0x9DCF_50F5;
    pub const VOICE_DEF_GET_EQ_BUSS: u32 = 0xF964_120E;
    pub const PATCH_CREATE_ROUTING: u32 = 0xD668_B49C;
    pub const PATCH_GET_INFO: u32 = 0x9870_3DBC;
    pub const AT9_GET_SECTION_DETAILS: u32 = 0x2A9F_A501;
    // Additional voice-definition getters (return an opaque definition pointer), a
    // patch volume/routing edit, and the system lock/unlock (no-contention here).
    pub const VOICE_DEF_GET_SIMPLE_VOICE: u32 = 0x0D53_99CF;
    pub const VOICE_DEF_GET_MIXER_BUSS: u32 = 0xE0AC_8776;
    pub const VOICE_DEF_GET_COMPRESSOR_SIDE_CHAIN_BUSS: u32 = 0x1AF8_3512;
    pub const VOICE_DEF_GET_SCREAM_ATRAC9_VOICE: u32 = 0xCD63_A2BF;
    pub const VOICE_DEF_GET_SCREAM_VOICE: u32 = 0xCE53_BC33;
    /// The "template 1" voice - the stock player template - and the plain ATRAC9 voice.
    /// Both are definition getters like the ones above: the pointer is opaque and only
    /// its identity matters.
    pub const VOICE_DEF_GET_TEMPLATE1: u32 = 0xE9B5_72B7;
    pub const VOICE_DEF_GET_ATRAC9_VOICE: u32 = 0x14EF_65A0;
    /// The PSP SAS-emulation voice (vita-headers SceNgsUser 3.60). First imported by a 2011
    /// fighting title's audio thread at boot.
    pub const VOICE_DEF_GET_SAS_EMU_VOICE: u32 = 0x1F51_C2BA;
    /// The envelope buss (vita-headers SceNgsUser 3.60). First imported by a 2012 open-world
    /// title.
    pub const VOICE_DEF_GET_ENVELOPE_BUSS: u32 = 0xF6B6_8C31;
    /// `SceInt32 sceNgsSystemSetParamErrorCallback(SceNgsHSynSystem, SceNgsParamsErrorCallbackFunc)`
    /// (vita-headers `ngs_internal.h`, SceNgsUser 3.60): the callback a parameter block that
    /// fails validation is reported to.
    pub const SYSTEM_SET_PARAM_ERROR_CALLBACK: u32 = 0x5ADD_22DC;
    pub const VOICE_SET_PARAMS_BLOCK: u32 = 0xFB81_74B1;
    pub const VOICE_PATCH_SET_VOLUME: u32 = 0xA3C8_07BC;
    pub const PATCH_REMOVE_ROUTING: u32 = 0xD0C9_AE5A;
    pub const SYSTEM_LOCK: u32 = 0xB9D9_71F2;
    pub const SYSTEM_UNLOCK: u32 = 0x0A93_EA96;
}

/// SceAudio: low-level PCM audio-output ports.
pub mod audio {
    pub const OUT_OPEN_PORT: u32 = 0x5BC3_41E4;
    pub const OUT_OUTPUT: u32 = 0x02DB_3F5F;
    pub const OUT_SET_VOLUME: u32 = 0x6416_7F11;
    pub const OUT_RELEASE_PORT: u32 = 0x69E2_E6B5;
    pub const OUT_GET_ADOPT: u32 = 0x12FB_1767;
    /// `sceAudioOutGetRestSample`: how much of what a port was handed is still to play.
    pub const OUT_GET_REST_SAMPLE: u32 = 0x9A53_70C4;
}

/// SceVideodec / SceAvcdec (library `0x163C3727`) and SceCodecEngine (`0x469AB062`):
/// the guest's own H.264 decoder and the memory it works in. Every NID here is from the
/// MIT vita-headers database (`db/360/SceAvcodecUser.yml`).
pub mod videodec {
    pub const VIDEODEC_QUERY_MEM_SIZE: u32 = 0x6731_BB2D;
    pub const VIDEODEC_INIT_LIBRARY: u32 = 0xF1AF_65A3;
    pub const VIDEODEC_INIT_LIBRARY_WITH_UNMAP_MEM: u32 = 0x230A_78FF;
    pub const VIDEODEC_TERM_LIBRARY: u32 = 0x3A5F_4924;
    pub const AVCDEC_QUERY_DECODER_MEM_SIZE: u32 = 0x97E9_5EDB;
    pub const AVCDEC_CREATE_DECODER: u32 = 0xE82B_B69B;
    pub const AVCDEC_DELETE_DECODER: u32 = 0x8A0E_359E;
    pub const AVCDEC_DECODE_AVAILABLE_SIZE: u32 = 0x4416_73E3;
    pub const AVCDEC_DECODE: u32 = 0xD619_0A06;
    pub const AVCDEC_DECODE_STOP: u32 = 0x9648_D853;
    pub const AVCDEC_DECODE_FLUSH: u32 = 0x25F3_1020;
    pub const CODEC_ENGINE_OPEN_UNMAP_MEM_BLOCK: u32 = 0xF0B4_C892;
    pub const CODEC_ENGINE_CLOSE_UNMAP_MEM_BLOCK: u32 = 0x95EA_3B3E;
    pub const CODEC_ENGINE_ALLOC_MEMORY_FROM_UNMAP_MEM_BLOCK: u32 = 0x1A3A_53E5;
    pub const CODEC_ENGINE_FREE_MEMORY_FROM_UNMAP_MEM_BLOCK: u32 = 0x6A31_831D;
}

/// SceAvPlayer (library `0xFA10CE65`): the system movie player - see `vita::avplayer`. NIDs from
/// `db/360/SceAvPlayer.yml`.
pub mod avplayer {
    pub const INIT: u32 = 0x4C84_7ADF;
    pub const ADD_SOURCE: u32 = 0xBC83_C8FD;
    pub const START: u32 = 0x2ACB_4217;
    pub const STOP: u32 = 0xBD35_E360;
    pub const PAUSE: u32 = 0x34FD_744B;
    pub const RESUME: u32 = 0x11FF_162D;
    pub const CLOSE: u32 = 0x7AA2_9B2D;
    pub const IS_ACTIVE: u32 = 0x2E4F_F35F;
    pub const CURRENT_TIME: u32 = 0x804D_CECD;
    pub const JUMP_TO_TIME: u32 = 0x5B7D_B4BC;
    pub const SET_LOOPING: u32 = 0xEC10_3ADF;
    pub const STREAM_COUNT: u32 = 0x2CD8_6FD6;
    pub const GET_STREAM_INFO: u32 = 0x34E2_D370;
    pub const ENABLE_STREAM: u32 = 0x7012_7AB8;
    pub const DISABLE_STREAM: u32 = 0x1536_5ECE;
    pub const GET_VIDEO_DATA: u32 = 0x8BC3_221B;
    pub const GET_AUDIO_DATA: u32 = 0xA10F_C252;
}

/// SceAudiodec (library `0x2AA62046`): the guest's own audio decoder. A movie's sound
/// track goes through this. NIDs from `db/360/SceAvcodecUser.yml`.
pub mod audiodec {
    pub const INIT_LIBRARY: u32 = 0x445C_2CEF;
    pub const TERM_LIBRARY: u32 = 0x4571_9B9D;
    pub const CREATE_DECODER: u32 = 0x4DFD_3AAA;
    pub const DELETE_DECODER: u32 = 0xE7A2_4E16;
    pub const CLEAR_CONTEXT: u32 = 0xF72F_9B64;
    pub const GET_INTERNAL_ERROR: u32 = 0x883B_0CF5;
    pub const GET_CONTEXT_SIZE: u32 = 0xDB71_2ABC;
    pub const CREATE_DECODER_EXTERNAL: u32 = 0x5608_5DFB;
    pub const DELETE_DECODER_EXTERNAL: u32 = 0xE4EA_05BB;
    pub const DECODE: u32 = 0xCCDA_BA04;
    /// `sceAudiodecDecodeNFrames`: several frames in one call, which is how a movie's
    /// audio track is fed. The same decoder, run once per frame - see `vita::audiodec`.
    pub const DECODE_N_FRAMES: u32 = 0x8018_AA9B;
}

/// What [`name`] returns for a NID it does not know. A NID gets its name in the same
/// change that gives it a handler, so link-time import coverage is checked against this
/// (see `link`), which turns "one missing NID revealed per boot" into one list.
pub const UNKNOWN_NAME: &str = "<unknown>";

/// A human-readable name for a `(library_nid, func_nid)` pair, for logging and
/// the unimplemented-call report. Falls back to the raw NIDs.
pub fn name(func_nid: u32) -> &'static str {
    use {
        atomic as at, audio as au, audiodec as ad, audioin, avplayer as avp, ctrl as c,
        display as d, fiber as fb, gxm as g, http, ime, iofilemgr as io, libkernel as lk, livearea,
        lwsync as lw, net as nt, ngs as ng, np, np_party, pgf, processmgr as pm, pvf as pv, rudp,
        services as sv, sync as sy, sysmem as s, threadmgr as tm, videodec as vd, voice as vo, xml,
    };
    match func_nid {
        // SceVideodec / SceAvcdec, and the codec engine's memory.
        vd::VIDEODEC_QUERY_MEM_SIZE => "sceVideodecQueryMemSize",
        vd::VIDEODEC_INIT_LIBRARY => "sceVideodecInitLibrary",
        vd::VIDEODEC_INIT_LIBRARY_WITH_UNMAP_MEM => "sceVideodecInitLibraryWithUnmapMem",
        vd::VIDEODEC_TERM_LIBRARY => "sceVideodecTermLibrary",
        vd::AVCDEC_QUERY_DECODER_MEM_SIZE => "sceAvcdecQueryDecoderMemSize",
        vd::AVCDEC_CREATE_DECODER => "sceAvcdecCreateDecoder",
        vd::AVCDEC_DELETE_DECODER => "sceAvcdecDeleteDecoder",
        vd::AVCDEC_DECODE_AVAILABLE_SIZE => "sceAvcdecDecodeAvailableSize",
        vd::AVCDEC_DECODE => "sceAvcdecDecode",
        vd::AVCDEC_DECODE_STOP => "sceAvcdecDecodeStop",
        vd::AVCDEC_DECODE_FLUSH => "sceAvcdecDecodeFlush",
        vd::CODEC_ENGINE_OPEN_UNMAP_MEM_BLOCK => "sceCodecEngineOpenUnmapMemBlock",
        vd::CODEC_ENGINE_CLOSE_UNMAP_MEM_BLOCK => "sceCodecEngineCloseUnmapMemBlock",
        vd::CODEC_ENGINE_ALLOC_MEMORY_FROM_UNMAP_MEM_BLOCK => {
            "sceCodecEngineAllocMemoryFromUnmapMemBlock"
        }
        vd::CODEC_ENGINE_FREE_MEMORY_FROM_UNMAP_MEM_BLOCK => {
            "sceCodecEngineFreeMemoryFromUnmapMemBlock"
        }
        // SceAvPlayer.
        avp::INIT => "sceAvPlayerInit",
        avp::ADD_SOURCE => "sceAvPlayerAddSource",
        avp::START => "sceAvPlayerStart",
        avp::STOP => "sceAvPlayerStop",
        avp::PAUSE => "sceAvPlayerPause",
        avp::RESUME => "sceAvPlayerResume",
        avp::CLOSE => "sceAvPlayerClose",
        avp::IS_ACTIVE => "sceAvPlayerIsActive",
        avp::CURRENT_TIME => "sceAvPlayerCurrentTime",
        avp::JUMP_TO_TIME => "sceAvPlayerJumpToTime",
        avp::SET_LOOPING => "sceAvPlayerSetLooping",
        avp::STREAM_COUNT => "sceAvPlayerStreamCount",
        avp::GET_STREAM_INFO => "sceAvPlayerGetStreamInfo",
        avp::ENABLE_STREAM => "sceAvPlayerEnableStream",
        avp::DISABLE_STREAM => "sceAvPlayerDisableStream",
        avp::GET_VIDEO_DATA => "sceAvPlayerGetVideoData",
        avp::GET_AUDIO_DATA => "sceAvPlayerGetAudioData",
        // SceAudiodec.
        ad::GET_CONTEXT_SIZE => "sceAudiodecGetContextSize",
        ad::CREATE_DECODER_EXTERNAL => "sceAudiodecCreateDecoderExternal",
        ad::DELETE_DECODER_EXTERNAL => "sceAudiodecDeleteDecoderExternal",
        ad::DECODE => "sceAudiodecDecode",
        ad::DECODE_N_FRAMES => "sceAudiodecDecodeNFrames",
        ad::INIT_LIBRARY => "sceAudiodecInitLibrary",
        ad::TERM_LIBRARY => "sceAudiodecTermLibrary",
        ad::CREATE_DECODER => "sceAudiodecCreateDecoder",
        ad::DELETE_DECODER => "sceAudiodecDeleteDecoder",
        ad::CLEAR_CONTEXT => "sceAudiodecClearContext",
        ad::GET_INTERNAL_ERROR => "sceAudiodecGetInternalError",
        // SceNet, offline.
        nt::SOCKET => "sceNetSocket",
        nt::SOCKET_CLOSE => "sceNetSocketClose",
        nt::BIND => "sceNetBind",
        nt::LISTEN => "sceNetListen",
        nt::ACCEPT => "sceNetAccept",
        nt::CONNECT => "sceNetConnect",
        nt::SEND => "sceNetSend",
        nt::SENDTO => "sceNetSendto",
        nt::SENDMSG => "sceNetSendmsg",
        nt::RECV => "sceNetRecv",
        nt::RECVFROM => "sceNetRecvfrom",
        nt::SHUTDOWN => "sceNetShutdown",
        nt::GETSOCKNAME => "sceNetGetsockname",
        nt::GETPEERNAME => "sceNetGetpeername",
        nt::SETSOCKOPT => "sceNetSetsockopt",
        nt::GETSOCKOPT => "sceNetGetsockopt",
        nt::GET_SOCK_INFO => "sceNetGetSockInfo",
        nt::SHOW_NETSTAT => "sceNetShowNetstat",
        nt::HTONL => "sceNetHtonl",
        nt::NTOHL => "sceNetNtohl",
        nt::HTONS => "sceNetHtons",
        nt::NTOHS => "sceNetNtohs",
        nt::INET_PTON => "sceNetInetPton",
        nt::INET_NTOP => "sceNetInetNtop",
        nt::ERRNO_LOC => "sceNetErrnoLoc",
        nt::RESOLVER_CREATE => "sceNetResolverCreate",
        nt::RESOLVER_DESTROY => "sceNetResolverDestroy",
        nt::RESOLVER_START_NTOA => "sceNetResolverStartNtoa",
        nt::RESOLVER_START_ATON => "sceNetResolverStartAton",
        nt::RESOLVER_GET_ERROR => "sceNetResolverGetError",
        nt::EPOLL_CREATE => "sceNetEpollCreate",
        nt::EPOLL_DESTROY => "sceNetEpollDestroy",
        nt::EPOLL_CONTROL => "sceNetEpollControl",
        nt::EPOLL_WAIT => "sceNetEpollWait",
        nt::EPOLL_ABORT => "sceNetEpollAbort",
        // SceFiber.
        fb::INITIALIZE_IMPL => "_sceFiberInitializeImpl",
        fb::INITIALIZE_WITH_INTERNAL_OPTION_IMPL => "_sceFiberInitializeWithInternalOptionImpl",
        fb::ATTACH_CONTEXT_AND_SWITCH => "_sceFiberAttachContextAndSwitch",
        fb::FINALIZE => "sceFiberFinalize",
        fb::GET_INFO => "sceFiberGetInfo",
        fb::GET_SELF => "sceFiberGetSelf",
        fb::RETURN_TO_THREAD => "sceFiberReturnToThread",
        fb::RUN => "sceFiberRun",
        fb::SWITCH => "sceFiberSwitch",
        ng::SYSTEM_GET_REQUIRED_MEMORY_SIZE => "sceNgsSystemGetRequiredMemorySize",
        ng::SYSTEM_INIT => "sceNgsSystemInit",
        ng::SYSTEM_UPDATE => "sceNgsSystemUpdate",
        ng::SYSTEM_RELEASE => "sceNgsSystemRelease",
        ng::SYSTEM_SET_FLAGS => "sceNgsSystemSetFlags",
        ng::RACK_GET_REQUIRED_MEMORY_SIZE => "sceNgsRackGetRequiredMemorySize",
        ng::RACK_INIT => "sceNgsRackInit",
        ng::RACK_GET_VOICE_HANDLE => "sceNgsRackGetVoiceHandle",
        ng::VOICE_GET_STATE_DATA => "sceNgsVoiceGetStateData",
        ng::VOICE_LOCK_PARAMS => "sceNgsVoiceLockParams",
        ng::VOICE_UNLOCK_PARAMS => "sceNgsVoiceUnlockParams",
        ng::VOICE_PLAY => "sceNgsVoicePlay",
        ng::VOICE_KEY_OFF => "sceNgsVoiceKeyOff",
        ng::VOICE_KILL => "sceNgsVoiceKill",
        ng::VOICE_INIT => "sceNgsVoiceInit",
        ng::VOICE_GET_INFO => "sceNgsVoiceGetInfo",
        ng::VOICE_GET_OUTPUT_PATCH => "sceNgsVoiceGetOutputPatch",
        ng::RACK_RELEASE => "sceNgsRackRelease",
        ng::VOICE_DEF_GET_COMPRESSOR_BUSS => "sceNgsVoiceDefGetCompressorBuss",
        ng::VOICE_DEF_GET_DELAY_BUSS => "sceNgsVoiceDefGetDelayBuss",
        ng::VOICE_DEF_GET_DISTORTION_BUSS => "sceNgsVoiceDefGetDistortionBuss",
        ng::VOICE_PAUSE => "sceNgsVoicePause",
        ng::VOICE_RESUME => "sceNgsVoiceResume",
        ng::VOICE_SET_FINISHED_CALLBACK => "sceNgsVoiceSetFinishedCallback",
        ng::VOICE_SET_MODULE_CALLBACK => "sceNgsVoiceSetModuleCallback",
        ng::VOICE_BYPASS_MODULE => "sceNgsVoiceBypassModule",
        ng::VOICE_GET_PARAMS_OUT_OF_RANGE => "sceNgsVoiceGetParamsOutOfRange",
        ng::VOICE_PATCH_SET_VOLUMES_MATRIX => "sceNgsVoicePatchSetVolumesMatrix",
        ng::VOICE_DEF_GET_SIMPLE_ATRAC9 => "sceNgsVoiceDefGetSimpleAtrac9Voice",
        ng::VOICE_DEF_GET_MASTER_BUSS => "sceNgsVoiceDefGetMasterBuss",
        ng::VOICE_DEF_GET_REVERB_BUSS => "sceNgsVoiceDefGetReverbBuss",
        ng::VOICE_DEF_GET_EQ_BUSS => "sceNgsVoiceDefGetEqBuss",
        ng::PATCH_CREATE_ROUTING => "sceNgsPatchCreateRouting",
        ng::PATCH_GET_INFO => "sceNgsPatchGetInfo",
        ng::AT9_GET_SECTION_DETAILS => "sceNgsAT9GetSectionDetails",
        au::OUT_OPEN_PORT => "sceAudioOutOpenPort",
        au::OUT_OUTPUT => "sceAudioOutOutput",
        au::OUT_SET_VOLUME => "sceAudioOutSetVolume",
        au::OUT_RELEASE_PORT => "sceAudioOutReleasePort",
        au::OUT_GET_ADOPT => "sceAudioOutGetAdopt",
        g::INITIALIZE => "sceGxmInitialize",
        g::VSH_INITIALIZE => "sceGxmVshInitialize",
        g::TERMINATE => "sceGxmTerminate",
        g::MAP_MEMORY => "sceGxmMapMemory",
        g::MAP_VERTEX_USSE_MEMORY => "sceGxmMapVertexUsseMemory",
        g::MAP_FRAGMENT_USSE_MEMORY => "sceGxmMapFragmentUsseMemory",
        g::CREATE_CONTEXT => "sceGxmCreateContext",
        g::DESTROY_CONTEXT => "sceGxmDestroyContext",
        g::CREATE_RENDER_TARGET => "sceGxmCreateRenderTarget",
        g::DESTROY_RENDER_TARGET => "sceGxmDestroyRenderTarget",
        g::COLOR_SURFACE_INIT => "sceGxmColorSurfaceInit",
        g::COLOR_SURFACE_INIT_DISABLED => "sceGxmColorSurfaceInitDisabled",
        g::DEPTH_STENCIL_SURFACE_INIT => "sceGxmDepthStencilSurfaceInit",
        g::DEPTH_STENCIL_SURFACE_INIT_DISABLED => "sceGxmDepthStencilSurfaceInitDisabled",
        g::SYNC_OBJECT_CREATE => "sceGxmSyncObjectCreate",
        g::SYNC_OBJECT_DESTROY => "sceGxmSyncObjectDestroy",
        g::SHADER_PATCHER_CREATE => "sceGxmShaderPatcherCreate",
        g::SHADER_PATCHER_DESTROY => "sceGxmShaderPatcherDestroy",
        g::PROGRAM_CHECK => "sceGxmProgramCheck",
        g::SHADER_PATCHER_REGISTER_PROGRAM => "sceGxmShaderPatcherRegisterProgram",
        g::SHADER_PATCHER_UNREGISTER_PROGRAM => "sceGxmShaderPatcherUnregisterProgram",
        g::SHADER_PATCHER_FORCE_UNREGISTER_PROGRAM => "sceGxmShaderPatcherForceUnregisterProgram",
        g::TRANSFER_COPY => "sceGxmTransferCopy",
        g::TRANSFER_DOWNSCALE => "sceGxmTransferDownscale",
        g::SHADER_PATCHER_CREATE_VERTEX_PROGRAM => "sceGxmShaderPatcherCreateVertexProgram",
        g::SHADER_PATCHER_CREATE_FRAGMENT_PROGRAM => "sceGxmShaderPatcherCreateFragmentProgram",
        g::VERTEX_PROGRAM_GET_PROGRAM => "sceGxmVertexProgramGetProgram",
        g::FRAGMENT_PROGRAM_GET_PROGRAM => "sceGxmFragmentProgramGetProgram",
        g::SHADER_PATCHER_RELEASE_VERTEX_PROGRAM => "sceGxmShaderPatcherReleaseVertexProgram",
        g::SHADER_PATCHER_GET_VERTEX_PROGRAM_REF_COUNT => {
            "sceGxmShaderPatcherGetVertexProgramRefCount"
        }
        g::SHADER_PATCHER_GET_FRAGMENT_PROGRAM_REF_COUNT => {
            "sceGxmShaderPatcherGetFragmentProgramRefCount"
        }
        g::SHADER_PATCHER_RELEASE_FRAGMENT_PROGRAM => "sceGxmShaderPatcherReleaseFragmentProgram",
        g::PROGRAM_FIND_PARAMETER_BY_NAME => "sceGxmProgramFindParameterByName",
        g::SHADER_PATCHER_GET_PROGRAM_FROM_ID => "sceGxmShaderPatcherGetProgramFromId",
        g::PROGRAM_PARAMETER_GET_RESOURCE_INDEX => "sceGxmProgramParameterGetResourceIndex",
        g::PROGRAM_GET_PARAMETER_COUNT => "sceGxmProgramGetParameterCount",
        g::PROGRAM_GET_PARAMETER => "sceGxmProgramGetParameter",
        g::PROGRAM_PARAMETER_GET_CATEGORY => "sceGxmProgramParameterGetCategory",
        g::PROGRAM_PARAMETER_GET_TYPE => "sceGxmProgramParameterGetType",
        g::PROGRAM_PARAMETER_IS_REG_FORMAT => "sceGxmProgramParameterIsRegFormat",
        g::PROGRAM_PARAMETER_GET_INDEX => "sceGxmProgramParameterGetIndex",
        g::PROGRAM_PARAMETER_GET_COMPONENT_COUNT => "sceGxmProgramParameterGetComponentCount",
        g::PROGRAM_PARAMETER_GET_CONTAINER_INDEX => "sceGxmProgramParameterGetContainerIndex",
        g::PROGRAM_PARAMETER_GET_ARRAY_SIZE => "sceGxmProgramParameterGetArraySize",
        g::PROGRAM_PARAMETER_GET_NAME => "sceGxmProgramParameterGetName",
        g::BEGIN_SCENE => "sceGxmBeginScene",
        g::END_SCENE => "sceGxmEndScene",
        g::SET_VERTEX_PROGRAM => "sceGxmSetVertexProgram",
        g::SET_FRAGMENT_PROGRAM => "sceGxmSetFragmentProgram",
        g::RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER => "sceGxmReserveVertexDefaultUniformBuffer",
        g::SET_UNIFORM_DATA_F => "sceGxmSetUniformDataF",
        g::SET_VERTEX_STREAM => "sceGxmSetVertexStream",
        g::DRAW => "sceGxmDraw",
        g::DRAW_INSTANCED => "sceGxmDrawInstanced",
        g::PAD_HEARTBEAT => "sceGxmPadHeartbeat",
        g::DISPLAY_QUEUE_ADD_ENTRY => "sceGxmDisplayQueueAddEntry",
        g::DISPLAY_QUEUE_FINISH => "sceGxmDisplayQueueFinish",
        g::FINISH => "sceGxmFinish",
        g::SET_FRAGMENT_TEXTURE => "sceGxmSetFragmentTexture",
        g::TEXTURE_INIT_LINEAR => "sceGxmTextureInitLinear",
        g::TEXTURE_INIT_LINEAR_STRIDED => "sceGxmTextureInitLinearStrided",
        g::TEXTURE_INIT_SWIZZLED => "sceGxmTextureInitSwizzled",
        g::TEXTURE_INIT_SWIZZLED_ARBITRARY => "sceGxmTextureInitSwizzledArbitrary",
        g::TEXTURE_INIT_TILED => "sceGxmTextureInitTiled",
        g::TEXTURE_SET_DATA => "sceGxmTextureSetData",
        g::TEXTURE_SET_FORMAT => "sceGxmTextureSetFormat",
        g::TEXTURE_SET_MAG_FILTER => "sceGxmTextureSetMagFilter",
        g::TEXTURE_SET_MIN_FILTER => "sceGxmTextureSetMinFilter",
        g::TEXTURE_SET_MIP_FILTER => "sceGxmTextureSetMipFilter",
        g::TEXTURE_SET_U_ADDR_MODE => "sceGxmTextureSetUAddrMode",
        g::TEXTURE_SET_V_ADDR_MODE => "sceGxmTextureSetVAddrMode",
        g::TEXTURE_GET_U_ADDR_MODE => "sceGxmTextureGetUAddrMode",
        g::TEXTURE_GET_V_ADDR_MODE => "sceGxmTextureGetVAddrMode",
        g::TEXTURE_GET_MIP_FILTER => "sceGxmTextureGetMipFilter",
        g::TEXTURE_GET_DATA => "sceGxmTextureGetData",
        g::TEXTURE_GET_WIDTH => "sceGxmTextureGetWidth",
        g::TEXTURE_GET_HEIGHT => "sceGxmTextureGetHeight",
        g::TEXTURE_GET_FORMAT => "sceGxmTextureGetFormat",
        g::SET_FRAGMENT_UNIFORM_BUFFER => "sceGxmSetFragmentUniformBuffer",
        g::SET_VERTEX_UNIFORM_BUFFER => "sceGxmSetVertexUniformBuffer",
        g::RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER => "sceGxmReserveFragmentDefaultUniformBuffer",
        g::SET_VERTEX_DEFAULT_UNIFORM_BUFFER => "sceGxmSetVertexDefaultUniformBuffer",
        g::SET_FRAGMENT_DEFAULT_UNIFORM_BUFFER => "sceGxmSetFragmentDefaultUniformBuffer",
        d::SET_FRAME_BUF => "sceDisplaySetFrameBuf",
        c::PEEK_BUFFER_POSITIVE => "sceCtrlPeekBufferPositive",
        c::PEEK_BUFFER_POSITIVE2 => "sceCtrlPeekBufferPositive2",
        c::READ_BUFFER_POSITIVE => "sceCtrlReadBufferPositive",
        c::PEEK_BUFFER_NEGATIVE => "sceCtrlPeekBufferNegative",
        c::READ_BUFFER_NEGATIVE => "sceCtrlReadBufferNegative",
        c::SET_SAMPLING_MODE => "sceCtrlSetSamplingMode",
        c::SET_SAMPLING_MODE_EXT => "sceCtrlSetSamplingModeExt",
        c::GET_SAMPLING_MODE => "sceCtrlGetSamplingMode",
        c::GET_SAMPLING_MODE_EXT => "sceCtrlGetSamplingModeExt",
        c::PEEK_BUFFER_POSITIVE_EXT => "sceCtrlPeekBufferPositiveExt",
        c::PEEK_BUFFER_POSITIVE_EXT2 => "sceCtrlPeekBufferPositiveExt2",
        c::PEEK_BUFFER_NEGATIVE2 => "sceCtrlPeekBufferNegative2",
        c::READ_BUFFER_POSITIVE2 => "sceCtrlReadBufferPositive2",
        c::READ_BUFFER_POSITIVE_EXT => "sceCtrlReadBufferPositiveExt",
        c::READ_BUFFER_POSITIVE_EXT2 => "sceCtrlReadBufferPositiveExt2",
        c::READ_BUFFER_NEGATIVE2 => "sceCtrlReadBufferNegative2",
        s::ALLOC_MEM_BLOCK => "sceKernelAllocMemBlock",
        s::GET_MEM_BLOCK_BASE => "sceKernelGetMemBlockBase",
        s::ALLOC_MEM_BLOCK_FOR_VM => "sceKernelAllocMemBlockForVM",
        s::OPEN_VM_DOMAIN => "sceKernelOpenVMDomain",
        s::CLOSE_VM_DOMAIN => "sceKernelCloseVMDomain",
        s::SYNC_VM_DOMAIN => "sceKernelSyncVMDomain",
        lk::CLIB_PRINTF => "sceClibPrintf",
        lk::CLIB_VPRINTF => "sceClibVprintf",
        lk::CLIB_SNPRINTF => "sceClibSnprintf",
        lk::CLIB_VSNPRINTF => "sceClibVsnprintf",
        lk::CLIB_MEMCPY => "sceClibMemcpy",
        lk::CLIB_MEMCPY_SAFE => "sceClibMemcpy_safe",
        lk::STACK_CHK_FAIL => "__stack_chk_fail",
        lk::CLIB_MEMMOVE => "sceClibMemmove",
        lk::CLIB_MEMSET => "sceClibMemset",
        lk::CLIB_MEMCMP => "sceClibMemcmp",
        lk::CLIB_STRNLEN => "sceClibStrnlen",
        lk::CLIB_STRNCPY => "sceClibStrncpy",
        lk::CLIB_STRNCMP => "sceClibStrncmp",
        lk::CLIB_STRCMP => "sceClibStrcmp",
        lk::CLIB_STRRCHR => "sceClibStrrchr",
        lk::CLIB_STRNCASECMP => "sceClibStrncasecmp",
        lk::CLIB_MSPACE_CREATE => "sceClibMspaceCreate",
        lk::CLIB_MSPACE_DESTROY => "sceClibMspaceDestroy",
        lk::CLIB_MSPACE_MALLOC => "sceClibMspaceMalloc",
        lk::CLIB_MSPACE_FREE => "sceClibMspaceFree",
        lk::CLIB_MSPACE_MEMALIGN => "sceClibMspaceMemalign",
        lk::GET_TLS_ADDR => "sceKernelGetTLSAddr",
        lk::GET_EVENT_FLAG_INFO => "sceKernelGetEventFlagInfo",
        lk::CREATE_MSG_PIPE => "sceKernelCreateMsgPipe",
        lk::SEND_MSG_PIPE => "sceKernelSendMsgPipe",
        lk::RECEIVE_MSG_PIPE => "sceKernelReceiveMsgPipe",
        lk::TRY_SEND_MSG_PIPE => "sceKernelTrySendMsgPipe",
        lk::TRY_RECEIVE_MSG_PIPE => "sceKernelTryReceiveMsgPipe",
        lk::GET_THREAD_TLS_ADDR => "sceKernelGetThreadTLSAddr",
        lk::GET_RANDOM_NUMBER => "sceKernelGetRandomNumber",
        lk::GET_PROCESS_TIME => "sceKernelGetProcessTime",
        lk::GET_PROCESS_TIME_WIDE => "sceKernelGetProcessTimeWide",
        lk::GET_THREAD_EXIT_STATUS => "sceKernelGetThreadExitStatus",
        lk::EXIT_PROCESS => "sceKernelExitProcess",
        pm::POWER_TICK => "sceKernelPowerTick",
        pm::POWER_LOCK => "sceKernelPowerLock",
        pm::POWER_UNLOCK => "sceKernelPowerUnlock",
        pm::GET_CURRENT_PROCESS => "sceKernelGetCurrentProcess",
        pm::GET_REMOTE_PROCESS_TIME => "sceKernelGetRemoteProcessTime",
        pm::GET_PROCESS_PARAM => "sceKernelGetProcessParam",
        pm::GET_STDIN => "sceKernelGetStdin",
        pm::GET_STDOUT => "sceKernelGetStdout",
        pm::GET_STDERR => "sceKernelGetStderr",
        pm::LIBC_TIME => "sceKernelLibcTime",
        pm::LIBC_GMTIME_R => "sceKernelLibcGmtime_r",
        pm::LIBC_LOCALTIME_R => "sceKernelLibcLocaltime_r",
        pm::LIBC_MKTIME => "sceKernelLibcMktime",
        pm::LIBC_CLOCK => "sceKernelLibcClock",
        tm::GET_PROCESS_ID => "sceKernelGetProcessId",
        sv::SYSMODULE_IS_LOADED => "sceSysmoduleIsLoaded",
        sv::NET_INIT => "sceNetInit",
        sv::NET_GET_MAC_ADDRESS => "sceNetGetMacAddress",
        sv::NET_CTL_INIT => "sceNetCtlInit",
        sv::NET_CTL_INET_GET_STATE => "sceNetCtlInetGetState",
        sv::NET_CTL_INET_GET_INFO => "sceNetCtlInetGetInfo",
        sv::NET_CTL_INET_REGISTER_CALLBACK => "sceNetCtlInetRegisterCallback",
        sv::HTTP_INIT => "sceHttpInit",
        xml::MEM_ALLOCATOR_CTOR => "sce::Xml::MemAllocator::MemAllocator",
        xml::MEM_ALLOCATOR_DTOR => "sce::Xml::MemAllocator::~MemAllocator",
        xml::INITIALIZER_CTOR => "sce::Xml::Initializer::Initializer",
        xml::INITIALIZER_DTOR => "sce::Xml::Initializer::~Initializer",
        xml::INITIALIZER_INITIALIZE => "sce::Xml::Initializer::initialize",
        xml::BUILDER_CTOR => "sce::Xml::Dom::DocumentBuilder::DocumentBuilder",
        xml::BUILDER_DTOR => "sce::Xml::Dom::DocumentBuilder::~DocumentBuilder",
        xml::BUILDER_INITIALIZE => "sce::Xml::Dom::DocumentBuilder::initialize",
        xml::BUILDER_GET_DOCUMENT => "sce::Xml::Dom::DocumentBuilder::getDocument",
        xml::BUILDER_SET_RESOLVE_ENTITY => "sce::Xml::Dom::DocumentBuilder::setResolveEntity",
        xml::BUILDER_SET_SKIP_IGNORABLE_TEXT => {
            "sce::Xml::Dom::DocumentBuilder::setSkipIgnorableText"
        }
        xml::BUILDER_SET_SKIP_IGNORABLE_WHITESPACE => {
            "sce::Xml::Dom::DocumentBuilder::setSkipIgnorableWhiteSpace"
        }
        xml::BUILDER_PARSE => "sce::Xml::Dom::DocumentBuilder::parse",
        xml::DOCUMENT_DTOR => "sce::Xml::Dom::Document::~Document",
        xml::DOCUMENT_GET_ROOT => "sce::Xml::Dom::Document::getRoot",
        xml::DOCUMENT_GET_FIRST_CHILD => "sce::Xml::Dom::Document::getFirstChild",
        xml::DOCUMENT_GET_SIBLING => "sce::Xml::Dom::Document::getSibling",
        xml::DOCUMENT_GET_FIRST_ATTR => "sce::Xml::Dom::Document::getFirstAttr",
        xml::DOCUMENT_GET_NODE_NAME => "sce::Xml::Dom::Document::getNodeName",
        xml::DOCUMENT_GET_NODE_TYPE => "sce::Xml::Dom::Document::getNodeType",
        xml::DOCUMENT_GET_TEXT => "sce::Xml::Dom::Document::getText",
        xml::NODE_CTOR => "sce::Xml::Dom::Node::Node",
        xml::NODE_DTOR => "sce::Xml::Dom::Node::~Node",
        xml::NODE_GET_NODE_NAME => "sce::Xml::Dom::Node::getNodeName",
        xml::NODE_GET_NODE_VALUE => "sce::Xml::Dom::Node::getNodeValue",
        xml::STRING_CTOR => "sce::Xml::String::String",
        pgf::NEW_LIB => "sceFontNewLib",
        pgf::DONE_LIB => "sceFontDoneLib",
        pgf::OPEN => "sceFontOpen",
        pgf::OPEN_USER_MEMORY => "sceFontOpenUserMemory",
        pgf::OPEN_USER_FILE => "sceFontOpenUserFile",
        pgf::FIND_OPTIMUM_FONT => "sceFontFindOptimumFont",
        pvf::FIND_OPTIMUM_FONT => "scePvfFindOptimumFont",
        pgf::CLOSE => "sceFontClose",
        pgf::GET_CHAR_INFO => "sceFontGetCharInfo",
        pgf::GET_FONT_INFO => "sceFontGetFontInfo",
        pgf::GET_CHAR_GLYPH_IMAGE => "sceFontGetCharGlyphImage",
        audioin::OPEN_PORT => "sceAudioInOpenPort",
        audioin::RELEASE_PORT => "sceAudioInReleasePort",
        audioin::INPUT => "sceAudioInInput",
        audioin::GET_ADOPT => "sceAudioInGetAdopt",
        audioin::GET_STATUS => "sceAudioInGetStatus",
        livearea::GET_FRAME_REVISION => "sceLiveAreaGetFrameRevision",
        livearea::GET_FRAME_USER_DATA => "sceLiveAreaGetFrameUserData",
        np::NP_CMP_NP_ID => "sceNpCmpNpId",
        np::NP_SET_PLATFORM_TYPE => "sceNpSetPlatformType",
        np::NP_BASIC_GET_BLOCK_LIST_ENTRY_COUNT => "sceNpBasicGetBlockListEntryCount",
        np::NP_BASIC_GET_BLOCK_LIST_ENTRIES => "sceNpBasicGetBlockListEntries",
        np::NP_BASIC_GET_GAME_PRESENCE_OF_FRIEND => "sceNpBasicGetGamePresenceOfFriend",
        np::NP_COMMERCE2_ABORT_REQ => "sceNpCommerce2AbortReq",
        np::NP_COMMERCE2_DESTROY_GET_PRODUCT_INFO_LIST_RESULT => {
            "sceNpCommerce2DestroyGetProductInfoListResult"
        }
        np::NP_COMMERCE2_SHOW_PS_STORE_ICON => "sceNpCommerce2ShowPsStoreIcon",
        np::NP_COMMERCE2_HIDE_PS_STORE_ICON => "sceNpCommerce2HidePsStoreIcon",
        np::NP_LOOKUP_ABORT_REQUEST => "sceNpLookupAbortRequest",
        np::NP_LOOKUP_NP_ID => "sceNpLookupNpId",
        np::NP_LOOKUP_USER_PROFILE => "sceNpLookupUserProfile",
        np::NP_LOOKUP_WAIT_ASYNC => "sceNpLookupWaitAsync",
        np::NP_WORD_FILTER_INIT => "sceNpWordFilterInit",
        np::NP_WORD_FILTER_TERM => "sceNpWordFilterTerm",
        np::NP_WORD_FILTER_CREATE_TITLE_CTX => "sceNpWordFilterCreateTitleCtx",
        np::NP_WORD_FILTER_DELETE_TITLE_CTX => "sceNpWordFilterDeleteTitleCtx",
        np::NP_WORD_FILTER_CREATE_REQUEST => "sceNpWordFilterCreateRequest",
        np::NP_WORD_FILTER_DELETE_REQUEST => "sceNpWordFilterDeleteRequest",
        np::NP_WORD_FILTER_ABORT_REQUEST => "sceNpWordFilterAbortRequest",
        np::NP_WORD_FILTER_SANITIZE_COMMENT_ASYNC => "sceNpWordFilterSanitizeCommentAsync",
        np::NP_WORD_FILTER_POLL_ASYNC => "sceNpWordFilterPollAsync",
        np::NEAR_INITIALIZE => "sceNearInitialize",
        np::NEAR_FINALIZE => "sceNearFinalize",
        np::NEAR_REFRESH => "sceNearRefresh",
        np::NEAR_SET_GIFT => "sceNearSetGift",
        np::NEAR_GET_GIFT => "sceNearGetGift",
        np::NEAR_DELETE_GIFT => "sceNearDeleteGift",
        np::NEAR_GET_DISCOVERED_GIFTS => "sceNearGetDiscoveredGifts",
        np::NEAR_GET_NEIGHBORS => "sceNearGetNeighbors",
        np::NEAR_GET_DISCOVERED_GIFT_INFO => "sceNearGetDiscoveredGiftInfo",
        np::NEAR_GET_DISCOVERED_GIFT_SENDER => "sceNearGetDiscoveredGiftSender",
        np::NEAR_GET_DISCOVERED_GIFT_STATUS => "sceNearGetDiscoveredGiftStatus",
        np::NEAR_CONVERT_DISCOVERED_GIFT_PARAM => "sceNearConvertDiscoveredGiftParam",
        np::NEAR_DELETE_DISCOVERED_GIFT => "sceNearDeleteDiscoveredGift",
        np::NEAR_OPEN_DISCOVERED_GIFT_IMAGE => "sceNearOpenDiscoveredGiftImage",
        np::NEAR_READ_DISCOVERED_GIFT_IMAGE => "sceNearReadDiscoveredGiftImage",
        np::NEAR_CLOSE_DISCOVERED_GIFT_IMAGE => "sceNearCloseDiscoveredGiftImage",
        np::NEAR_OPEN_RECEIVED_GIFT_DATA => "sceNearOpenReceivedGiftData",
        np::NEAR_READ_RECEIVED_GIFT_DATA => "sceNearReadReceivedGiftData",
        np::NEAR_CLOSE_RECEIVED_GIFT_DATA => "sceNearCloseReceivedGiftData",
        np::NEAR_FINALIZE_AND_LAUNCH_NEAR_APP => "sceNearFinalizeAndLaunchNearApp",
        np::NEAR_LAUNCH_NEAR_APP_FOR_UPDATE => "sceNearLaunchNearAppForUpdate",
        ime::OPEN => "sceImeOpen",
        ime::UPDATE => "sceImeUpdate",
        ime::CLOSE => "sceImeClose",
        ime::SET_TEXT => "sceImeSetText",
        ime::SET_CARET => "sceImeSetCaret",
        ime::SET_PREEDIT_GEOMETRY => "sceImeSetPreeditGeometry",
        http::CREATE_TEMPLATE => "sceHttpCreateTemplate",
        http::DELETE_TEMPLATE => "sceHttpDeleteTemplate",
        http::CREATE_CONNECTION_WITH_URL => "sceHttpCreateConnectionWithURL",
        http::CREATE_CONNECTION => "sceHttpCreateConnection",
        http::CREATE_REQUEST => "sceHttpCreateRequest",
        http::SET_AUTH_INFO_CALLBACK => "sceHttpSetAuthInfoCallback",
        http::SET_REDIRECT_CALLBACK => "sceHttpSetRedirectCallback",
        http::GET_ALL_RESPONSE_HEADERS => "sceHttpGetAllResponseHeaders",
        http::PARSE_RESPONSE_HEADER => "sceHttpParseResponseHeader",
        http::URI_BUILD => "sceHttpUriBuild",
        http::DELETE_CONNECTION => "sceHttpDeleteConnection",
        http::CREATE_REQUEST_WITH_URL => "sceHttpCreateRequestWithURL",
        http::CREATE_REQUEST2 => "sceHttpCreateRequest2",
        http::CREATE_REQUEST_WITH_URL2 => "sceHttpCreateRequestWithURL2",
        http::DELETE_REQUEST => "sceHttpDeleteRequest",
        http::SET_CONNECT_TIMEOUT => "sceHttpSetConnectTimeOut",
        http::SET_SEND_TIMEOUT => "sceHttpSetSendTimeOut",
        http::SET_RECV_TIMEOUT => "sceHttpSetRecvTimeOut",
        http::SET_RESOLVE_TIMEOUT => "sceHttpSetResolveTimeOut",
        http::SET_RESOLVE_RETRY => "sceHttpSetResolveRetry",
        http::SET_REQUEST_CONTENT_LENGTH => "sceHttpSetRequestContentLength",
        http::URI_ESCAPE => "sceHttpUriEscape",
        http::ADD_REQUEST_HEADER => "sceHttpAddRequestHeader",
        http::REMOVE_REQUEST_HEADER => "sceHttpRemoveRequestHeader",
        http::SEND_REQUEST => "sceHttpSendRequest",
        http::ABORT_REQUEST => "sceHttpAbortRequest",
        http::GET_STATUS_CODE => "sceHttpGetStatusCode",
        http::GET_RESPONSE_CONTENT_LENGTH => "sceHttpGetResponseContentLength",
        http::READ_DATA => "sceHttpReadData",
        http::SSL_LOAD_CERT => "sceHttpsLoadCert",
        http::SSL_SET_SSL_CALLBACK => "sceHttpsSetSslCallback",
        http::SSL_GET_SSL_ERROR => "sceHttpsGetSslError",
        http::SSL_UNLOAD_CERT => "sceHttpsUnloadCert",
        http::SSL_ENABLE_OPTION => "sceHttpsEnableOption",
        http::SSL_DISABLE_OPTION => "sceHttpsDisableOption",
        http::GET_LAST_ERRNO => "sceHttpGetLastErrno",
        http::SET_AUTH_ENABLED => "sceHttpSetAuthEnabled",
        http::GET_AUTH_ENABLED => "sceHttpGetAuthEnabled",
        http::SET_AUTO_REDIRECT => "sceHttpSetAutoRedirect",
        http::GET_AUTO_REDIRECT => "sceHttpGetAutoRedirect",
        sv::SSL_INIT => "sceSslInit",
        sv::NP_INIT => "sceNpInit",
        sv::NP_REGISTER_SERVICE_STATE_CALLBACK => "sceNpRegisterServiceStateCallback",
        sv::NP_BASIC_INIT => "sceNpBasicInit",
        sv::NP_BASIC_REGISTER_HANDLER => "sceNpBasicRegisterHandler",
        sv::NP_BASIC_CHECK_CALLBACK => "sceNpBasicCheckCallback",
        sv::NP_BASIC_GET_FRIEND_LIST_ENTRY_COUNT => "sceNpBasicGetFriendListEntryCount",
        sv::RTC_GET_CURRENT_CLOCK => "sceRtcGetCurrentClock",
        sv::RTC_GET_CURRENT_TICK => "sceRtcGetCurrentTick",
        sv::RTC_GET_WIN32_FILE_TIME => "sceRtcGetWin32FileTime",
        sv::RTC_GET_ACCUMULATIVE_TIME => "sceRtcGetAccumulativeTime",
        sv::RTC_GET_TICK_RESOLUTION => "sceRtcGetTickResolution",
        sv::RTC_SET_TIME64_T => "sceRtcSetTime64_t",
        sv::APPUTIL_SAVEDATA_DATA_REMOVE => "sceAppUtilSaveDataDataRemove",
        sv::APPUTIL_SAVEDATA_GET_QUOTA => "sceAppUtilSaveDataGetQuota",
        sv::APPUTIL_RECEIVE_APP_EVENT => "sceAppUtilReceiveAppEvent",
        sv::APPUTIL_APP_EVENT_PARSE_NEAR_GIFT => "sceAppUtilAppEventParseNearGift",
        sv::APPUTIL_APP_EVENT_PARSE_NP_BASIC_JOINABLE_PRESENCE => {
            "sceAppUtilAppEventParseNpBasicJoinablePresence"
        }
        sv::APPUTIL_APP_EVENT_PARSE_NP_INVITE_MESSAGE => "sceAppUtilAppEventParseNpInviteMessage",
        sv::APPUTIL_APP_EVENT_PARSE_LIVE_AREA => "sceAppUtilAppEventParseLiveArea",
        sv::APPUTIL_APP_EVENT_PARSE_NP_APP_DATA_MESSAGE => {
            "sceAppUtilAppEventParseNpAppDataMessage"
        }
        sv::NET_CTL_INET_GET_RESULT => "sceNetCtlInetGetResult",
        sv::NET_CTL_ADHOC_GET_RESULT => "sceNetCtlAdhocGetResult",
        sv::APPMGR_LAUNCH_APP_BY_URI => "sceAppMgrLaunchAppByUri",
        sv::APPMGR_LAUNCH_APP_BY_NAME => "sceAppMgrLaunchAppByName",
        sv::APPMGR_LAUNCH_APP_BY_NAME2 => "sceAppMgrLaunchAppByName2",
        sv::APPMGR_GET_APP_PARAM => "sceAppMgrGetAppParam",
        sv::APPMGR_GAME_DATA_MOUNT => "sceAppMgrGameDataMount",
        sv::APPMGR_UMOUNT => "sceAppMgrUmount",
        sv::APPMGR_GET_DEV_INFO => "sceAppMgrGetDevInfo",
        sv::SHELL_UTIL_LOCK => "sceShellUtilLock",
        sv::SHELL_UTIL_UNLOCK => "sceShellUtilUnlock",
        sv::PROMOTER_UTILITY_DELETE_PKG => "scePromoterUtilityDeletePkg",
        sv::PROMOTER_UTILITY_PROMOTE_PKG_WITH_RIF => "scePromoterUtilityPromotePkgWithRif",
        sv::REG_MGR_GET_KEY_INT => "sceRegMgrGetKeyInt",
        sv::REG_MGR_GET_KEY_STR => "sceRegMgrGetKeyStr",
        sv::KERNEL_GET_SYSTEM_SW_VERSION => "sceKernelGetSystemSwVersion",
        sv::KERNEL_LOAD_START_MODULE => "sceKernelLoadStartModule",
        sv::KERNEL_STOP_UNLOAD_MODULE => "sceKernelStopUnloadModule",
        sv::VSH_SEARCH_MODULE_BY_NAME => "_vshKernelSearchModuleByName",
        sv::TAI_LOAD_KERNEL_MODULE => "taiLoadKernelModule",
        sv::TAI_START_KERNEL_MODULE_FOR_USER => "taiStartKernelModuleForUser",
        sv::TAI_STOP_UNLOAD_KERNEL_MODULE_FOR_USER => "taiStopUnloadKernelModuleForUser",
        sv::POWER_REQUEST_COLD_RESET => "scePowerRequestColdReset",
        sv::NET_ETHER_NTOSTR => "sceNetEtherNtostr",
        sv::SQLITE3_OPEN_V2 => "sqlite3_open_v2",
        sv::SQLITE3_CLOSE => "sqlite3_close",
        sv::SQLITE3_PREPARE_V2 => "sqlite3_prepare_v2",
        sv::SQLITE3_FINALIZE => "sqlite3_finalize",
        sv::SQLITE3_STEP => "sqlite3_step",
        sv::SQLITE3_BIND_TEXT => "sqlite3_bind_text",
        sv::SHELL_UTIL_INIT_EVENTS => "sceShellUtilInitEvents",
        sv::PROMOTER_UTILITY_INIT => "scePromoterUtilityInit",
        sv::PROMOTER_UTILITY_EXIT => "scePromoterUtilityExit",
        sv::SYSMODULE_LOAD_MODULE_INTERNAL => "sceSysmoduleLoadModuleInternal",
        sv::SYSMODULE_LOAD_MODULE_INTERNAL_WITH_ARG => "sceSysmoduleLoadModuleInternalWithArg",
        sv::SYSMODULE_UNLOAD_MODULE_INTERNAL => "sceSysmoduleUnloadModuleInternal",
        sv::SYSMODULE_UNLOAD_MODULE_INTERNAL_WITH_ARG => "sceSysmoduleUnloadModuleInternalWithArg",
        sv::APPUTIL_MUSIC_MOUNT => "sceAppUtilMusicMount",
        sv::SQLITE_CONFIG_MALLOC_METHODS => "sceSqliteConfigMallocMethods",
        sv::SQLITE3_COLUMN_TEXT => "sqlite3_column_text",
        sv::SQLITE3_COLUMN_INT => "sqlite3_column_int",
        sv::APPMGR_LOAD_EXEC => "sceAppMgrLoadExec",
        sv::APPMGR_RECEIVE_SYSTEM_EVENT => "sceAppMgrReceiveSystemEvent",
        sv::MOTION_SET_DEADBAND => "sceMotionSetDeadband",
        sv::MOTION_SET_ANGLE_THRESHOLD => "sceMotionSetAngleThreshold",
        sv::MOTION_GET_ANGLE_THRESHOLD => "sceMotionGetAngleThreshold",
        sv::APP_MGR_GET_BUDGET_INFO => "sceAppMgrGetBudgetInfo",
        sv::SHARED_FB_OPEN => "_sceSharedFbOpen",
        sv::SHARED_FB_CLOSE => "sceSharedFbClose",
        sv::SHARED_FB_BEGIN => "sceSharedFbBegin",
        sv::SHARED_FB_END => "sceSharedFbEnd",
        sv::SHARED_FB_GET_INFO => "sceSharedFbGetInfo",
        sv::MOTION_SET_TILT_CORRECTION => "sceMotionSetTiltCorrection",
        sv::MOTION_GET_DEADBAND => "sceMotionGetDeadband",
        sv::MOTION_GET_TILT_CORRECTION => "sceMotionGetTiltCorrection",
        sv::MOTION_ROTATE_YAW => "sceMotionRotateYaw",
        sv::RTC_GET_DAY_OF_WEEK => "sceRtcGetDayOfWeek",
        sv::RTC_FORMAT_RFC3339_LOCAL_TIME => "sceRtcFormatRFC3339LocalTime",
        sv::RTC_FORMAT_RFC3339 => "sceRtcFormatRFC3339",
        sv::RTC_GET_DAYS_IN_MONTH => "sceRtcGetDaysInMonth",
        sv::RTC_IS_LEAP_YEAR => "sceRtcIsLeapYear",
        sv::RTC_CHECK_VALID => "sceRtcCheckValid",
        sv::RTC_COMPARE_TICK => "sceRtcCompareTick",
        sv::RTC_SET_TIME_T => "sceRtcSetTime_t",
        sv::RTC_SET_WIN32_FILE_TIME => "sceRtcSetWin32FileTime",
        sv::RTC_GET_DOS_TIME => "sceRtcGetDosTime",
        sv::RTC_SET_DOS_TIME => "sceRtcSetDosTime",
        sv::APPMGR_ACQUIRE_BGM_PORT => "sceAppMgrAcquireBgmPort",
        sv::APPMGR_RELEASE_BGM_PORT => "sceAppMgrReleaseBgmPort",
        sv::RAZOR_CPU_WRITE_FIBER_ULT_PKT => "_sceRazorCpuWriteFiberUltPkt",
        sv::ULOBJ_DBG_REGISTER => "SceUlobjDbg_D7F0F610",
        sv::ULOBJ_DBG_UNREGISTER => "SceUlobjDbg_F9C0F5DA",
        sv::SHUTTER_SOUND_PLAY => "sceShutterSoundPlay",
        sv::PHOTO_EXPORT_FROM_DATA => "scePhotoExportFromData",
        sv::NP_GET_SERVICE_STATE => "sceNpGetServiceState",
        sv::NP_ACTIVITY_POST_STATUS => "sceNpActivityPostStatus",
        sv::NP_BASIC_UNREGISTER_HANDLER => "sceNpBasicUnregisterHandler",
        sv::NP_BASIC_SET_IN_GAME_PRESENCE => "sceNpBasicSetInGamePresence",
        sv::NP_BASIC_GET_GAME_JOINING_PRESENCE => "sceNpBasicGetGameJoiningPresence",
        sv::NP_BASIC_GET_FRIEND_LIST_ENTRIES => "sceNpBasicGetFriendListEntries",
        sv::NP_LOOKUP_CREATE_TITLE_CTX => "sceNpLookupCreateTitleCtx",
        sv::NP_LOOKUP_DELETE_REQUEST => "sceNpLookupDeleteRequest",
        sv::NP_LOOKUP_USER_PROFILE_ASYNC => "sceNpLookupUserProfileAsync",
        sv::NP_LOOKUP_POLL_ASYNC => "sceNpLookupPollAsync",
        sv::NP_AUTH_CREATE_START_REQUEST => "sceNpAuthCreateStartRequest",
        sv::NP_AUTH_DESTROY_REQUEST => "sceNpAuthDestroyRequest",
        sv::NP_AUTH_GET_TICKET => "sceNpAuthGetTicket",
        sv::NP_AUTH_GET_TICKET_PARAM => "sceNpAuthGetTicketParam",
        sv::NP_AUTH_GET_ENTITLEMENT_BY_ID => "sceNpAuthGetEntitlementById",
        sv::NP_AUTH_GET_ENTITLEMENT_ID_LIST => "sceNpAuthGetEntitlementIdList",
        s::FIND_MEM_BLOCK_BY_ADDR => "sceKernelFindMemBlockByAddr",
        s::GET_MEM_BLOCK_INFO_BY_ADDR => "sceKernelGetMemBlockInfoByAddr",
        s::GET_MEM_BLOCK_INFO_BY_RANGE => "sceKernelGetMemBlockInfoByRange",
        s::GET_MODEL => "sceKernelGetModel",
        s::GET_MODEL_FOR_CDIALOG => "sceKernelGetModelForCDialog",
        s::IS_PS_VITA_TV => "sceKernelIsPSVitaTV",
        sv::MOTION_GET_STATE => "sceMotionGetState",
        sv::RTC_GET_CURRENT_CLOCK_LOCAL_TIME => "sceRtcGetCurrentClockLocalTime",
        sv::RTC_GET_TICK => "sceRtcGetTick",
        sv::RTC_GET_TIME64_T => "sceRtcGetTime64_t",
        sv::RTC_GET_TIME_T => "sceRtcGetTime_t",
        sv::RTC_GET_CURRENT_NETWORK_TICK => "sceRtcGetCurrentNetworkTick",
        sv::RTC_SET_TICK => "sceRtcSetTick",
        sv::RTC_CONVERT_UTC_TO_LOCAL_TIME => "sceRtcConvertUtcToLocalTime",
        sv::RTC_CONVERT_LOCAL_TIME_TO_UTC => "sceRtcConvertLocalTimeToUtc",
        sv::RTC_TICK_ADD_TICKS => "sceRtcTickAddTicks",
        sv::RTC_TICK_ADD_MICROSECONDS => "sceRtcTickAddMicroseconds",
        sv::RTC_TICK_ADD_SECONDS => "sceRtcTickAddSeconds",
        sv::RTC_TICK_ADD_MINUTES => "sceRtcTickAddMinutes",
        sv::RTC_TICK_ADD_HOURS => "sceRtcTickAddHours",
        sv::RTC_TICK_ADD_DAYS => "sceRtcTickAddDays",
        sv::RTC_TICK_ADD_WEEKS => "sceRtcTickAddWeeks",
        sv::RTC_TICK_ADD_MONTHS => "sceRtcTickAddMonths",
        sv::RTC_TICK_ADD_YEARS => "sceRtcTickAddYears",
        sv::FIOS_OVERLAY_GET_LIST => "sceFiosOverlayGetList02",
        sv::FIOS_OVERLAY_THREAD_SET_DISABLED => "sceFiosOverlayThreadSetDisabled02",
        sv::FIOS_OVERLAY_GET_RECOMMENDED_SCHEDULER => "sceFiosOverlayGetRecommendedScheduler02",
        sv::FIOS_OVERLAY_ADD_FOR_PROCESS => "sceFiosOverlayAddForProcess02",
        sv::FIOS_OVERLAY_GET_INFO_FOR_PROCESS => "sceFiosOverlayGetInfoForProcess02",
        sv::FIOS_OVERLAY_MODIFY_FOR_PROCESS => "sceFiosOverlayModifyForProcess02",
        sv::FIOS_OVERLAY_REMOVE_FOR_PROCESS => "sceFiosOverlayRemoveForProcess02",
        sv::FIOS_OVERLAY_RESOLVE_SYNC => "sceFiosOverlayResolveSync02",
        sv::FIOS_OVERLAY_RESOLVE_WITH_RANGE_SYNC => "sceFiosOverlayResolveWithRangeSync02",
        sv::FIOS_OVERLAY_THREAD_IS_DISABLED => "sceFiosOverlayThreadIsDisabled02",
        sv::ULOBJ_REGISTER_PROTOCOL_REVISION => "_sceUlobjMgrRegisterLibultProtocolRevision",
        sv::APPUTIL_INIT => "sceAppUtilInit",
        sv::APPUTIL_SYSTEM_PARAM_GET_INT => "sceAppUtilSystemParamGetInt",
        sv::APPUTIL_APP_PARAM_GET_INT => "sceAppUtilAppParamGetInt",
        sv::LIVE_AREA_GET_STATUS => "sceLiveAreaGetStatus",
        sv::LIVE_AREA_UPDATE_FRAME_ASYNC => "sceLiveAreaUpdateFrameAsync",
        sv::LIVE_AREA_UPDATE_FRAME_SYNC => "sceLiveAreaUpdateFrameSync",
        sv::NP_SCORE_INIT => "sceNpScoreInit",
        sv::NP_SCORE_TERM => "sceNpScoreTerm",
        sv::NP_SCORE_CREATE_TITLE_CTX => "sceNpScoreCreateTitleCtx",
        sv::NP_MANAGER_GET_NP_ID => "sceNpManagerGetNpId",
        sv::NP_MANAGER_GET_ACCOUNT_REGION => "sceNpManagerGetAccountRegion",
        sv::NP_MANAGER_GET_CONTENT_RATING_FLAG => "sceNpManagerGetContentRatingFlag",
        sv::NP_MANAGER_GET_CHAT_RESTRICTION_FLAG => "sceNpManagerGetChatRestrictionFlag",
        sv::NP_LOOKUP_CREATE_REQUEST => "sceNpLookupCreateRequest",
        sv::NP_MESSAGE_SYNC_MESSAGE => "sceNpMessageSyncMessage",
        sv::NP_TUS_CREATE_REQUEST => "sceNpTusCreateRequest",
        sv::NP_COMMERCE2_START_EMPTY_STORE_CHECK => "sceNpCommerce2StartEmptyStoreCheck",
        sv::NP_COMMERCE2_CREATE_SESSION_GET_RESULT => "sceNpCommerce2CreateSessionGetResult",
        sv::NP_COMMERCE2_CREATE_CTX => "sceNpCommerce2CreateCtx",
        sv::NP_COMMERCE2_CREATE_SESSION_CREATE_REQ => "sceNpCommerce2CreateSessionCreateReq",
        sv::NP_COMMERCE2_CREATE_SESSION_START => "sceNpCommerce2CreateSessionStart",
        sv::APP_MGR_GET_APP_STATE => "_sceAppMgrGetAppState",
        sv::APP_MGR_IS_GAME_PROGRAM => "sceAppMgrIsGameProgram",
        sv::NET_CTL_CHECK_CALLBACK => "sceNetCtlCheckCallback",
        sv::APPUTIL_DRM_OPEN => "sceAppUtilDrmOpen",
        sv::APPUTIL_DRM_CLOSE => "sceAppUtilDrmClose",
        sv::APPUTIL_SAVEDATA_SLOT_GET_PARAM => "sceAppUtilSaveDataSlotGetParam",
        sv::APPUTIL_SAVEDATA_SLOT_CREATE => "sceAppUtilSaveDataSlotCreate",
        sv::APPUTIL_SAVEDATA_SLOT_SET_PARAM => "sceAppUtilSaveDataSlotSetParam",
        sv::APPUTIL_SAVEDATA_SLOT_DELETE => "sceAppUtilSaveDataSlotDelete",
        sv::APPUTIL_SAVEDATA_DATA_SAVE => "sceAppUtilSaveDataDataSave",
        sv::APPUTIL_SAVE_SAFE_MEMORY => "sceAppUtilSaveSafeMemory",
        sv::APPUTIL_LOAD_SAFE_MEMORY => "sceAppUtilLoadSafeMemory",
        sv::NP_CHECK_CALLBACK => "sceNpCheckCallback",
        sv::TOUCH_SET_SAMPLING_STATE => "sceTouchSetSamplingState",
        sv::TOUCH_GET_SAMPLING_STATE => "sceTouchGetSamplingState",
        sv::TOUCH_READ => "sceTouchRead",
        sv::TOUCH_PEEK => "sceTouchPeek",
        sv::TOUCH_GET_PANEL_INFO => "sceTouchGetPanelInfo",
        sv::CAMERA_OPEN => "sceCameraOpen",
        sv::CAMERA_CLOSE => "sceCameraClose",
        sv::CAMERA_START => "sceCameraStart",
        sv::CAMERA_STOP => "sceCameraStop",
        sv::CAMERA_READ => "sceCameraRead",
        sv::CAMERA_GET_REVERSE => "sceCameraGetReverse",
        sv::CAMERA_SET_REVERSE => "sceCameraSetReverse",
        sv::CAMERA_SET_BACKLIGHT => "sceCameraSetBacklight",
        sv::CAMERA_SET_WHITE_BALANCE => "sceCameraSetWhiteBalance",
        sv::CAMERA_IS_ACTIVE => "sceCameraIsActive",
        sv::CAMERA_GET_ANTI_FLICKER => "sceCameraGetAntiFlicker",
        sv::CAMERA_GET_AUTO_CONTROL_HOLD => "sceCameraGetAutoControlHold",
        sv::CAMERA_GET_BACKLIGHT => "sceCameraGetBacklight",
        sv::CAMERA_GET_BRIGHTNESS => "sceCameraGetBrightness",
        sv::CAMERA_GET_CONTRAST => "sceCameraGetContrast",
        sv::CAMERA_GET_DEVICE_LOCATION => "sceCameraGetDeviceLocation",
        sv::CAMERA_GET_EV => "sceCameraGetEV",
        sv::CAMERA_GET_EFFECT => "sceCameraGetEffect",
        sv::CAMERA_GET_EXPOSURE_CEILING => "sceCameraGetExposureCeiling",
        sv::CAMERA_GET_GAIN => "sceCameraGetGain",
        sv::CAMERA_GET_ISO => "sceCameraGetISO",
        sv::CAMERA_GET_IMAGE_QUALITY => "sceCameraGetImageQuality",
        sv::CAMERA_GET_NIGHTMODE => "sceCameraGetNightmode",
        sv::CAMERA_GET_NOISE_REDUCTION => "sceCameraGetNoiseReduction",
        sv::CAMERA_GET_SATURATION => "sceCameraGetSaturation",
        sv::CAMERA_GET_SHARPNESS => "sceCameraGetSharpness",
        sv::CAMERA_GET_SHARPNESS_OFF => "sceCameraGetSharpnessOff",
        sv::CAMERA_GET_WHITE_BALANCE => "sceCameraGetWhiteBalance",
        sv::CAMERA_GET_ZOOM => "sceCameraGetZoom",
        sv::CAMERA_SET_ANTI_FLICKER => "sceCameraSetAntiFlicker",
        sv::CAMERA_SET_AUTO_CONTROL_HOLD => "sceCameraSetAutoControlHold",
        sv::CAMERA_SET_BRIGHTNESS => "sceCameraSetBrightness",
        sv::CAMERA_SET_CONTRAST => "sceCameraSetContrast",
        sv::CAMERA_SET_EV => "sceCameraSetEV",
        sv::CAMERA_SET_EFFECT => "sceCameraSetEffect",
        sv::CAMERA_SET_EXPOSURE_CEILING => "sceCameraSetExposureCeiling",
        sv::CAMERA_SET_GAIN => "sceCameraSetGain",
        sv::CAMERA_SET_ISO => "sceCameraSetISO",
        sv::CAMERA_SET_IMAGE_QUALITY => "sceCameraSetImageQuality",
        sv::CAMERA_SET_NIGHTMODE => "sceCameraSetNightmode",
        sv::CAMERA_SET_NOISE_REDUCTION => "sceCameraSetNoiseReduction",
        sv::CAMERA_SET_SATURATION => "sceCameraSetSaturation",
        sv::CAMERA_SET_SHARPNESS => "sceCameraSetSharpness",
        sv::CAMERA_SET_SHARPNESS_OFF => "sceCameraSetSharpnessOff",
        sv::CAMERA_SET_ZOOM => "sceCameraSetZoom",
        sv::LOCATION_OPEN => "sceLocationOpen",
        sv::LOCATION_CLOSE => "sceLocationClose",
        sv::LOCATION_REOPEN => "sceLocationReopen",
        sv::LOCATION_GET_METHOD => "sceLocationGetMethod",
        sv::LOCATION_CONFIRM => "sceLocationConfirm",
        sv::LOCATION_CONFIRM_GET_STATUS => "sceLocationConfirmGetStatus",
        sv::LOCATION_CONFIRM_GET_RESULT => "sceLocationConfirmGetResult",
        sv::LOCATION_CONFIRM_ABORT => "sceLocationConfirmAbort",
        sv::LOCATION_GET_LOCATION => "sceLocationGetLocation",
        sv::LOCATION_GET_LOCATION_WITH_TIMEOUT => "sceLocationGetLocationWithTimeout",
        sv::LOCATION_CANCEL_GET_LOCATION => "sceLocationCancelGetLocation",
        sv::LOCATION_GET_HEADING => "sceLocationGetHeading",
        sv::LOCATION_GET_PERMISSION => "sceLocationGetPermission",
        sv::LOCATION_DENY_APPLICATION => "sceLocationDenyApplication",
        sv::LOCATION_TERM => "sceLocationTerm",
        sv::LOCATION_SET_THREAD_PARAMETER => "sceLocationSetThreadParameter",
        sv::JPEGENC_GET_CONTEXT_SIZE => "sceJpegEncoderGetContextSize",
        sv::JPEGENC_INIT_WITH_PARAM => "sceJpegEncoderInitWithParam",
        sv::JPEGENC_SET_HEADER_MODE => "sceJpegEncoderSetHeaderMode",
        sv::JPEGENC_INIT => "sceJpegEncoderInit",
        sv::JPEGENC_END => "sceJpegEncoderEnd",
        sv::JPEGENC_SET_OUTPUT_ADDR => "sceJpegEncoderSetOutputAddr",
        sv::JPEGENC_SET_COMPRESSION_RATIO => "sceJpegEncoderSetCompressionRatio",
        sv::JPEGENC_SET_VALID_REGION => "sceJpegEncoderSetValidRegion",
        sv::JPEGENC_CSC => "sceJpegEncoderCsc",
        sv::JPEGENC_ENCODE => "sceJpegEncoderEncode",
        sv::JPEG_INIT_MJPEG => "sceJpegInitMJpeg",
        sv::JPEG_INIT_MJPEG_WITH_PARAM => "sceJpegInitMJpegWithParam",
        sv::JPEG_FINISH_MJPEG => "sceJpegFinishMJpeg",
        sv::JPEG_GET_OUTPUT_INFO => "sceJpegGetOutputInfo",
        sv::JPEG_DECODE_MJPEG_YCBCR => "sceJpegDecodeMJpegYCbCr",
        sv::JPEG_DECODE_MJPEG => "sceJpegDecodeMJpeg",
        sv::JPEG_MJPEG_CSC => "sceJpegMJpegCsc",
        sv::JPEG_CSC => "sceJpegCsc",
        sv::SYSTEM_GESTURE_INIT_PRIMITIVE_TOUCH_RECOGNIZER => {
            "sceSystemGestureInitializePrimitiveTouchRecognizer"
        }
        sv::SYSTEM_GESTURE_FINALIZE_PRIMITIVE_TOUCH_RECOGNIZER => {
            "sceSystemGestureFinalizePrimitiveTouchRecognizer"
        }
        sv::SYSTEM_GESTURE_RESET_PRIMITIVE_TOUCH_RECOGNIZER => {
            "sceSystemGestureResetPrimitiveTouchRecognizer"
        }
        sv::SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENTS => "sceSystemGestureGetPrimitiveTouchEvents",
        sv::SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENTS_COUNT => {
            "sceSystemGestureGetPrimitiveTouchEventsCount"
        }
        sv::SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENT_BY_INDEX => {
            "sceSystemGestureGetPrimitiveTouchEventByIndex"
        }
        sv::SYSTEM_GESTURE_UPDATE_PRIMITIVE_TOUCH_RECOGNIZER => {
            "sceSystemGestureUpdatePrimitiveTouchRecognizer"
        }
        sv::SYSTEM_GESTURE_CREATE_TOUCH_RECOGNIZER => "sceSystemGestureCreateTouchRecognizer",
        sv::SYSTEM_GESTURE_UPDATE_TOUCH_RECOGNIZER => "sceSystemGestureUpdateTouchRecognizer",
        sv::SYSTEM_GESTURE_GET_TOUCH_EVENTS_COUNT => "sceSystemGestureGetTouchEventsCount",
        sv::SYSTEM_GESTURE_GET_TOUCH_EVENT_BY_INDEX => "sceSystemGestureGetTouchEventByIndex",
        sv::SYSTEM_GESTURE_GET_TOUCH_RECOGNIZER_INFORMATION => {
            "sceSystemGestureGetTouchRecognizerInformation"
        }
        sv::SYSTEM_GESTURE_RESET_TOUCH_RECOGNIZER => "sceSystemGestureResetTouchRecognizer",
        sv::SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENT_BY_PRIMITIVE_ID => {
            "sceSystemGestureGetPrimitiveTouchEventByPrimitiveID"
        }
        sv::TOUCH_ENABLE_TOUCH_FORCE => "sceTouchEnableTouchForce",
        sv::SYSMODULE_LOAD_MODULE => "sceSysmoduleLoadModule",
        sv::APPUTIL_SYSTEM_PARAM_GET_STRING => "sceAppUtilSystemParamGetString",
        lw::CREATE_LW_MUTEX => "sceKernelCreateLwMutex",
        lw::DELETE_LW_MUTEX => "sceKernelDeleteLwMutex",
        lw::GET_LW_MUTEX_INFO => "sceKernelGetLwMutexInfo",
        lw::LOCK_LW_MUTEX => "sceKernelLockLwMutex",
        lw::LOCK_LW_MUTEX_CB => "sceKernelLockLwMutexCB",
        lw::LOCK_LW_MUTEX_0 => "sceKernelLockLwMutex_0",
        lw::TRY_LOCK_LW_MUTEX | lw::TRY_LOCK_LW_MUTEX_16XX => "sceKernelTryLockLwMutex",
        lw::UNLOCK_LW_MUTEX => "sceKernelUnlockLwMutex",
        lw::UNLOCK_LW_MUTEX2 => "sceKernelUnlockLwMutex2",
        lw::UNLOCK_LW_MUTEX_0 => "sceKernelUnlockLwMutex_0",
        lw::CREATE_LW_COND => "sceKernelCreateLwCond",
        lw::DELETE_LW_COND => "sceKernelDeleteLwCond",
        lw::WAIT_LW_COND => "sceKernelWaitLwCond",
        lw::WAIT_LW_COND_CB => "sceKernelWaitLwCondCB",
        lw::SIGNAL_LW_COND => "sceKernelSignalLwCond",
        lw::SIGNAL_LW_COND_ALL => "sceKernelSignalLwCondAll",
        lw::SIGNAL_LW_COND_TO => "sceKernelSignalLwCondTo",
        lk::CREATE_THREAD => "sceKernelCreateThread",
        lk::START_THREAD => "sceKernelStartThread",
        lk::WAIT_THREAD_END => "sceKernelWaitThreadEnd",
        lk::GET_THREAD_ID => "sceKernelGetThreadId",
        io::IO_OPEN => "sceIoOpen",
        io::IO_CLOSE => "sceIoClose",
        io::IO_READ => "sceIoRead",
        io::IO_WRITE => "sceIoWrite",
        io::IO_LSEEK => "sceIoLseek",
        io::IO_LSEEK32 => "sceIoLseek32",
        io::IO_PREAD => "sceIoPread",
        io::IO_PWRITE => "sceIoPwrite",
        io::IO_GETSTAT => "sceIoGetstat",
        io::IO_GETSTAT_BY_FD => "sceIoGetstatByFd",
        io::IO_CHSTAT_BY_FD => "sceIoChstatByFd",
        io::IO_MKDIR => "sceIoMkdir",
        io::IO_REMOVE => "sceIoRemove",
        io::IO_DOPEN => "sceIoDopen",
        io::IO_DREAD => "sceIoDread",
        io::IO_DCLOSE => "sceIoDclose",
        vo::INIT => "sceVoiceInit",
        vo::END => "sceVoiceEnd",
        vo::START => "sceVoiceStart",
        vo::STOP => "sceVoiceStop",
        vo::CREATE_PORT => "sceVoiceCreatePort",
        vo::DELETE_PORT => "sceVoiceDeletePort",
        vo::CONNECT_IPORT_TO_OPORT => "sceVoiceConnectIPortToOPort",
        vo::DISCONNECT_IPORT_FROM_OPORT => "sceVoiceDisconnectIPortFromOPort",
        vo::WRITE_TO_IPORT => "sceVoiceWriteToIPort",
        vo::READ_FROM_OPORT => "sceVoiceReadFromOPort",
        vo::GET_PORT_INFO => "sceVoiceGetPortInfo",
        tm::OPEN_TIMER => "sceKernelOpenTimer",
        tm::DELETE_TIMER => "sceKernelDeleteTimer",
        tm::START_TIMER => "sceKernelStartTimer",
        tm::GET_TIMER_TIME_WIDE => "sceKernelGetTimerTimeWide",
        tm::STOP_TIMER => "sceKernelStopTimer",
        tm::DELAY_THREAD => "sceKernelDelayThread",
        tm::DELETE_MSG_PIPE => "sceKernelDeleteMsgPipe",
        tm::EXIT_DELETE_THREAD => "sceKernelExitDeleteThread",
        tm::DELETE_THREAD => "sceKernelDeleteThread",
        tm::EXIT_THREAD => "sceKernelExitThread",
        sy::CREATE_MUTEX => "sceKernelCreateMutex",
        sy::LOCK_MUTEX => "sceKernelLockMutex",
        sy::LOCK_MUTEX_CB => "sceKernelLockMutexCB",
        sy::TRY_LOCK_MUTEX => "sceKernelTryLockMutex",
        sy::UNLOCK_MUTEX => "sceKernelUnlockMutex",
        sy::DELETE_MUTEX => "sceKernelDeleteMutex",
        sy::CLOSE_MUTEX => "sceKernelCloseMutex",
        sy::CREATE_SEMA | sy::CREATE_SEMA_16XX => "sceKernelCreateSema",
        sy::CREATE_RW_LOCK => "sceKernelCreateRWLock",
        sy::DELETE_RW_LOCK => "sceKernelDeleteRWLock",
        sy::LOCK_READ_RW_LOCK => "sceKernelLockReadRWLock",
        sy::LOCK_WRITE_RW_LOCK => "sceKernelLockWriteRWLock",
        sy::TRY_LOCK_READ_RW_LOCK => "sceKernelTryLockReadRWLock",
        sy::TRY_LOCK_WRITE_RW_LOCK => "sceKernelTryLockWriteRWLock",
        sy::UNLOCK_READ_RW_LOCK => "sceKernelUnlockReadRWLock",
        sy::UNLOCK_WRITE_RW_LOCK => "sceKernelUnlockWriteRWLock",
        sy::WAIT_SEMA => "sceKernelWaitSema",
        sy::SIGNAL_SEMA => "sceKernelSignalSema",
        sy::POLL_SEMA => "sceKernelPollSema",
        sy::DELETE_SEMA => "sceKernelDeleteSema",
        sy::CANCEL_SEMA => "sceKernelCancelSema",
        sy::CREATE_TIMER => "sceKernelCreateTimer",
        sy::GET_TIMER_TIME => "sceKernelGetTimerTime",
        sy::CREATE_EVENT_FLAG => "sceKernelCreateEventFlag",
        sy::SET_EVENT_FLAG => "sceKernelSetEventFlag",
        sy::WAIT_EVENT_FLAG => "sceKernelWaitEventFlag",
        sy::WAIT_EVENT_FLAG_CB => "sceKernelWaitEventFlagCB",
        sy::POLL_EVENT_FLAG => "sceKernelPollEventFlag",
        sy::CLEAR_EVENT_FLAG => "sceKernelClearEventFlag",
        sy::DELETE_EVENT_FLAG => "sceKernelDeleteEventFlag",
        sy::CREATE_SIMPLE_EVENT => "sceKernelCreateSimpleEvent",
        sy::DELETE_SIMPLE_EVENT => "sceKernelDeleteSimpleEvent",
        sy::OPEN_SIMPLE_EVENT => "sceKernelOpenSimpleEvent",
        sy::CLOSE_SIMPLE_EVENT => "sceKernelCloseSimpleEvent",
        sy::SET_EVENT => "sceKernelSetEvent",
        sy::WAIT_EVENT => "sceKernelWaitEvent",
        sy::WAIT_EVENT_CB => "sceKernelWaitEventCB",
        sy::POLL_EVENT => "sceKernelPollEvent",
        sy::CANCEL_EVENT => "sceKernelCancelEvent",
        sy::GET_SYSTEM_TIME_WIDE => "sceKernelGetSystemTimeWide",
        sy::CREATE_COND => "sceKernelCreateCond",
        sy::WAIT_COND => "sceKernelWaitCond",
        sy::SIGNAL_COND => "sceKernelSignalCond",
        sy::SIGNAL_COND_ALL => "sceKernelSignalCondAll",
        sy::DELETE_COND => "sceKernelDeleteCond",
        // GXM render-state setters, getters, cube texture, sampler-state setters.
        g::SET_CULL_MODE => "sceGxmSetCullMode",
        g::SET_TWO_SIDED_ENABLE => "sceGxmSetTwoSidedEnable",
        g::SET_FRONT_DEPTH_FUNC => "sceGxmSetFrontDepthFunc",
        g::SET_FRONT_DEPTH_BIAS => "sceGxmSetFrontDepthBias",
        g::SET_BACK_DEPTH_BIAS => "sceGxmSetBackDepthBias",
        g::SET_W_CLAMP_ENABLE => "sceGxmSetWClampEnable",
        g::SET_W_CLAMP_VALUE => "sceGxmSetWClampValue",
        g::SET_W_BUFFER_ENABLE => "sceGxmSetWBufferEnable",
        g::SET_BACK_DEPTH_FUNC => "sceGxmSetBackDepthFunc",
        g::SET_FRONT_DEPTH_WRITE_ENABLE => "sceGxmSetFrontDepthWriteEnable",
        g::SET_FRONT_FRAGMENT_PROGRAM_ENABLE => "sceGxmSetFrontFragmentProgramEnable",
        g::SET_BACK_FRAGMENT_PROGRAM_ENABLE => "sceGxmSetBackFragmentProgramEnable",
        g::SET_FRONT_POINT_LINE_WIDTH => "sceGxmSetFrontPointLineWidth",
        g::SET_FRONT_POLYGON_MODE => "sceGxmSetFrontPolygonMode",
        g::SET_FRONT_STENCIL_REF => "sceGxmSetFrontStencilRef",
        g::SET_FRONT_STENCIL_FUNC => "sceGxmSetFrontStencilFunc",
        g::SET_BACK_STENCIL_FUNC => "sceGxmSetBackStencilFunc",
        g::SET_VIEWPORT => "sceGxmSetViewport",
        g::SET_VIEWPORT_ENABLE => "sceGxmSetViewportEnable",
        g::SET_REGION_CLIP => "sceGxmSetRegionClip",
        g::COLOR_SURFACE_GET_FORMAT => "sceGxmColorSurfaceGetFormat",
        g::COLOR_SURFACE_GET_TYPE => "sceGxmColorSurfaceGetType",
        g::COLOR_SURFACE_GET_CLIP => "sceGxmColorSurfaceGetClip",
        g::COLOR_SURFACE_SET_FORMAT => "sceGxmColorSurfaceSetFormat",
        g::COLOR_SURFACE_GET_GAMMA_MODE => "sceGxmColorSurfaceGetGammaMode",
        g::COLOR_SURFACE_SET_DITHER_MODE => "sceGxmColorSurfaceSetDitherMode",
        g::COLOR_SURFACE_GET_DITHER_MODE => "sceGxmColorSurfaceGetDitherMode",
        g::COLOR_SURFACE_SET_CLIP => "sceGxmColorSurfaceSetClip",
        g::TEXTURE_GET_TYPE => "sceGxmTextureGetType",
        g::PROGRAM_PARAMETER_GET_SEMANTIC => "_sceGxmProgramParameterGetSemantic",
        g::PROGRAM_PARAMETER_GET_SEMANTIC_PUBLIC => "sceGxmProgramParameterGetSemantic",
        g::PROGRAM_PARAMETER_GET_SEMANTIC_INDEX => "sceGxmProgramParameterGetSemanticIndex",
        g::TEXTURE_INIT_CUBE => "sceGxmTextureInitCube",
        g::TEXTURE_SET_U_ADDR_MODE_SAFE => "sceGxmTextureSetUAddrModeSafe",
        g::TEXTURE_SET_V_ADDR_MODE_SAFE => "sceGxmTextureSetVAddrModeSafe",
        g::TEXTURE_SET_LOD_BIAS => "sceGxmTextureSetLodBias",
        g::COLOR_SURFACE_GET_DATA => "sceGxmColorSurfaceGetData",
        g::COLOR_SURFACE_GET_STRIDE_IN_PIXELS => "sceGxmColorSurfaceGetStrideInPixels",
        g::COLOR_SURFACE_SET_GAMMA_MODE => "sceGxmColorSurfaceSetGammaMode",
        g::GET_RENDER_TARGET_MEM_SIZE => "sceGxmGetRenderTargetMemSize",
        g::GET_NOTIFICATION_REGION => "sceGxmGetNotificationRegion",
        g::PROGRAM_GET_DEFAULT_UNIFORM_BUFFER_SIZE => "sceGxmProgramGetDefaultUniformBufferSize",
        g::FRAGMENT_PROGRAM_GET_PASS_TYPE => "sceGxmFragmentProgramGetPassType",
        g::TEXTURE_GET_MIPMAP_COUNT_UNSAFE => "sceGxmTextureGetMipmapCountUnsafe",
        g::TEXTURE_GET_MIPMAP_COUNT => "sceGxmTextureGetMipmapCount",
        g::TEXTURE_GET_STRIDE => "sceGxmTextureGetStride",
        g::TEXTURE_GET_LOD_BIAS => "sceGxmTextureGetLodBias",
        g::TEXTURE_GET_U_ADDR_MODE_SAFE => "sceGxmTextureGetUAddrModeSafe",
        g::TEXTURE_GET_V_ADDR_MODE_SAFE => "sceGxmTextureGetVAddrModeSafe",
        g::TEXTURE_GET_MAG_FILTER => "sceGxmTextureGetMagFilter",
        g::TEXTURE_GET_MIN_FILTER => "sceGxmTextureGetMinFilter",
        g::TEXTURE_GET_GAMMA_MODE => "sceGxmTextureGetGammaMode",
        g::TEXTURE_SET_GAMMA_MODE => "sceGxmTextureSetGammaMode",
        g::GET_PRECOMPUTED_DRAW_SIZE => "sceGxmGetPrecomputedDrawSize",
        g::PRECOMPUTED_DRAW_INIT => "sceGxmPrecomputedDrawInit",
        g::PRECOMPUTED_DRAW_SET_PARAMS => "sceGxmPrecomputedDrawSetParams",
        g::PRECOMPUTED_DRAW_SET_VERTEX_STREAM => "sceGxmPrecomputedDrawSetVertexStream",
        g::DRAW_PRECOMPUTED => "sceGxmDrawPrecomputed",
        g::GET_PRECOMPUTED_VERTEX_STATE_SIZE => "sceGxmGetPrecomputedVertexStateSize",
        g::GET_PRECOMPUTED_FRAGMENT_STATE_SIZE => "sceGxmGetPrecomputedFragmentStateSize",
        g::PRECOMPUTED_VERTEX_STATE_INIT => "sceGxmPrecomputedVertexStateInit",
        g::PRECOMPUTED_FRAGMENT_STATE_INIT => "sceGxmPrecomputedFragmentStateInit",
        g::PRECOMPUTED_VERTEX_STATE_SET_DEFAULT_UNIFORM_BUFFER => {
            "sceGxmPrecomputedVertexStateSetDefaultUniformBuffer"
        }
        g::PRECOMPUTED_FRAGMENT_STATE_SET_DEFAULT_UNIFORM_BUFFER => {
            "sceGxmPrecomputedFragmentStateSetDefaultUniformBuffer"
        }
        g::PRECOMPUTED_VERTEX_STATE_GET_DEFAULT_UNIFORM_BUFFER => {
            "sceGxmPrecomputedVertexStateGetDefaultUniformBuffer"
        }
        g::PRECOMPUTED_FRAGMENT_STATE_GET_DEFAULT_UNIFORM_BUFFER => {
            "sceGxmPrecomputedFragmentStateGetDefaultUniformBuffer"
        }
        g::PRECOMPUTED_VERTEX_STATE_SET_TEXTURE => "sceGxmPrecomputedVertexStateSetTexture",
        g::PRECOMPUTED_FRAGMENT_STATE_SET_TEXTURE => "sceGxmPrecomputedFragmentStateSetTexture",
        g::SET_PRECOMPUTED_VERTEX_STATE => "sceGxmSetPrecomputedVertexState",
        g::SET_PRECOMPUTED_FRAGMENT_STATE => "sceGxmSetPrecomputedFragmentState",
        g::DEPTH_STENCIL_SURFACE_SET_BACKGROUND_DEPTH => {
            "sceGxmDepthStencilSurfaceSetBackgroundDepth"
        }
        g::DEPTH_STENCIL_SURFACE_SET_BACKGROUND_STENCIL => {
            "sceGxmDepthStencilSurfaceSetBackgroundStencil"
        }
        g::DEPTH_STENCIL_SURFACE_SET_FORCE_LOAD_MODE => "sceGxmDepthStencilSurfaceSetForceLoadMode",
        g::DEPTH_STENCIL_SURFACE_SET_FORCE_STORE_MODE => {
            "sceGxmDepthStencilSurfaceSetForceStoreMode"
        }
        g::SET_BACK_DEPTH_WRITE_ENABLE => "sceGxmSetBackDepthWriteEnable",
        g::SET_BACK_POLYGON_MODE => "sceGxmSetBackPolygonMode",
        g::SET_VISIBILITY_BUFFER => "sceGxmSetVisibilityBuffer",
        g::SET_FRONT_VISIBILITY_TEST_ENABLE => "sceGxmSetFrontVisibilityTestEnable",
        g::SET_FRONT_VISIBILITY_TEST_INDEX => "sceGxmSetFrontVisibilityTestIndex",
        g::SET_FRONT_VISIBILITY_TEST_OP => "sceGxmSetFrontVisibilityTestOp",
        g::SET_BACK_VISIBILITY_TEST_ENABLE => "sceGxmSetBackVisibilityTestEnable",
        g::SET_BACK_VISIBILITY_TEST_INDEX => "sceGxmSetBackVisibilityTestIndex",
        g::SET_BACK_VISIBILITY_TEST_OP => "sceGxmSetBackVisibilityTestOp",
        g::UNMAP_MEMORY => "sceGxmUnmapMemory",
        g::UNMAP_VERTEX_USSE_MEMORY => "sceGxmUnmapVertexUsseMemory",
        g::UNMAP_FRAGMENT_USSE_MEMORY => "sceGxmUnmapFragmentUsseMemory",
        g::COLOR_SURFACE_GET_SCALE_MODE => "sceGxmColorSurfaceGetScaleMode",
        g::COLOR_SURFACE_SET_SCALE_MODE => "sceGxmColorSurfaceSetScaleMode",
        g::SET_YUV_PROFILE => "sceGxmSetYuvProfile",
        g::COLOR_SURFACE_SET_DATA => "sceGxmColorSurfaceSetData",
        g::PROGRAM_GET_TYPE => "sceGxmProgramGetType",
        g::PROGRAM_GET_FRAGMENT_PROGRAM_INPUTS => "sceGxmProgramGetFragmentProgramInputs",
        g::PROGRAM_GET_SIZE => "sceGxmProgramGetSize",
        g::PRECOMPUTED_DRAW_SET_PARAMS_INSTANCED => "sceGxmPrecomputedDrawSetParamsInstanced",
        g::PROGRAM_FIND_PARAMETER_BY_SEMANTIC => "_sceGxmProgramFindParameterBySemantic",
        g::PROGRAM_FIND_PARAMETER_BY_SEMANTIC_PUBLIC => "sceGxmProgramFindParameterBySemantic",
        g::RENDER_TARGET_GET_DRIVER_MEM_BLOCK => "sceGxmRenderTargetGetDriverMemBlock",
        g::NOTIFICATION_WAIT => "sceGxmNotificationWait",
        g::SET_VERTEX_TEXTURE => "_sceGxmSetVertexTexture",
        g::SET_VERTEX_TEXTURE_PUBLIC => "sceGxmSetVertexTexture",
        g::SHADER_PATCHER_GET_BUFFER_MEM_ALLOCATED => "sceGxmShaderPatcherGetBufferMemAllocated",
        g::SHADER_PATCHER_GET_VERTEX_USSE_MEM_ALLOCATED => {
            "sceGxmShaderPatcherGetVertexUsseMemAllocated"
        }
        g::SHADER_PATCHER_GET_FRAGMENT_USSE_MEM_ALLOCATED => {
            "sceGxmShaderPatcherGetFragmentUsseMemAllocated"
        }
        g::SHADER_PATCHER_GET_HOST_MEM_ALLOCATED => "sceGxmShaderPatcherGetHostMemAllocated",
        g::TRANSFER_FINISH => "sceGxmTransferFinish",
        g::TEXTURE_INIT_CUBE_ARBITRARY => "sceGxmTextureInitCubeArbitrary",
        g::TEXTURE_SET_PALETTE => "sceGxmTextureSetPalette",
        g::TEXTURE_GET_PALETTE => "sceGxmTextureGetPalette",
        g::PRECOMPUTED_DRAW_SET_ALL_VERTEX_STREAMS => "sceGxmPrecomputedDrawSetAllVertexStreams",
        g::PRECOMPUTED_FRAGMENT_STATE_SET_ALL_TEXTURES => {
            "sceGxmPrecomputedFragmentStateSetAllTextures"
        }
        g::PRECOMPUTED_VERTEX_STATE_SET_ALL_TEXTURES
        | g::PRECOMPUTED_VERTEX_STATE_SET_ALL_TEXTURES_16XX => {
            "sceGxmPrecomputedVertexStateSetAllTextures"
        }
        g::PRECOMPUTED_FRAGMENT_STATE_SET_ALL_UNIFORM_BUFFERS => {
            "sceGxmPrecomputedFragmentStateSetAllUniformBuffers"
        }
        g::PRECOMPUTED_FRAGMENT_STATE_SET_UNIFORM_BUFFER => {
            "sceGxmPrecomputedFragmentStateSetUniformBuffer"
        }
        g::PRECOMPUTED_VERTEX_STATE_SET_ALL_UNIFORM_BUFFERS => {
            "sceGxmPrecomputedVertexStateSetAllUniformBuffers"
        }
        g::PRECOMPUTED_VERTEX_STATE_SET_UNIFORM_BUFFER => {
            "sceGxmPrecomputedVertexStateSetUniformBuffer"
        }
        // NGS.
        ng::VOICE_DEF_GET_SIMPLE_VOICE => "sceNgsVoiceDefGetSimpleVoice",
        ng::VOICE_DEF_GET_MIXER_BUSS => "sceNgsVoiceDefGetMixerBuss",
        ng::VOICE_DEF_GET_COMPRESSOR_SIDE_CHAIN_BUSS => "sceNgsVoiceDefGetCompressorSideChainBuss",
        ng::VOICE_DEF_GET_SCREAM_ATRAC9_VOICE => "sceNgsVoiceDefGetScreamAtrac9Voice",
        ng::VOICE_DEF_GET_SCREAM_VOICE => "sceNgsVoiceDefGetScreamVoice",
        ng::VOICE_DEF_GET_TEMPLATE1 => "sceNgsVoiceDefGetTemplate1",
        ng::VOICE_DEF_GET_ATRAC9_VOICE => "sceNgsVoiceDefGetAtrac9Voice",
        ng::VOICE_DEF_GET_SAS_EMU_VOICE => "sceNgsVoiceDefGetSasEmuVoice",
        ng::VOICE_DEF_GET_ENVELOPE_BUSS => "sceNgsVoiceDefGetEnvelopeBuss",
        ng::SYSTEM_SET_PARAM_ERROR_CALLBACK => "sceNgsSystemSetParamErrorCallback",
        ng::VOICE_SET_PARAMS_BLOCK => "sceNgsVoiceSetParamsBlock",
        ng::VOICE_PATCH_SET_VOLUME => "sceNgsVoicePatchSetVolume",
        ng::PATCH_REMOVE_ROUTING => "sceNgsPatchRemoveRouting",
        ng::SYSTEM_LOCK => "sceNgsSystemLock",
        ng::SYSTEM_UNLOCK => "sceNgsSystemUnlock",
        // ScePvf (font).
        pv::NEW_LIB => "scePvfNewLib",
        pv::DONE_LIB => "scePvfDoneLib",
        pv::SET_EM => "scePvfSetEM",
        pv::OPEN => "scePvfOpen",
        pv::OPEN_USER_FILE => "scePvfOpenUserFile",
        pv::OPEN_USER_MEMORY => "scePvfOpenUserMemory",
        pv::CLOSE => "scePvfClose",
        pv::SET_RESOLUTION => "scePvfSetResolution",
        pv::SET_CHAR_SIZE => "scePvfSetCharSize",
        pv::SET_SKEW_VALUE => "scePvfSetSkewValue",
        pv::GET_FONT_INFO => "scePvfGetFontInfo",
        pv::GET_CHAR_INFO => "scePvfGetCharInfo",
        pv::GET_CHAR_IMAGE_RECT => "scePvfGetCharImageRect",
        pv::IS_ELEMENT => "scePvfIsElement",
        pv::GET_CHAR_GLYPH_IMAGE => "scePvfGetCharGlyphImage",
        pv::PIXEL_TO_POINT_H => "scePvfPixelToPointH",
        pv::PIXEL_TO_POINT_V => "scePvfPixelToPointV",
        // Threadmgr, sysmem, display additions.
        tm::GET_THREAD_CURRENT_PRIORITY | tm::GET_THREAD_CURRENT_PRIORITY_LIBKERNEL => {
            "sceKernelGetThreadCurrentPriority"
        }
        tm::REGISTER_THREAD_EVENT_HANDLER => "sceKernelRegisterThreadEventHandler",
        at::ADD_AND_GET_16 => "sceKernelAtomicAddAndGet16",
        at::ADD_AND_GET_32 => "sceKernelAtomicAddAndGet32",
        at::ADD_AND_GET_8 => "sceKernelAtomicAddAndGet8",
        at::ADD_UNLESS_16 => "sceKernelAtomicAddUnless16",
        at::ADD_UNLESS_32 => "sceKernelAtomicAddUnless32",
        at::ADD_UNLESS_8 => "sceKernelAtomicAddUnless8",
        at::AND_AND_GET_16 => "sceKernelAtomicAndAndGet16",
        at::AND_AND_GET_32 => "sceKernelAtomicAndAndGet32",
        at::AND_AND_GET_8 => "sceKernelAtomicAndAndGet8",
        at::CLEAR_AND_GET_16 => "sceKernelAtomicClearAndGet16",
        at::CLEAR_AND_GET_32 => "sceKernelAtomicClearAndGet32",
        at::CLEAR_AND_GET_8 => "sceKernelAtomicClearAndGet8",
        at::CLEAR_MASK_16 => "sceKernelAtomicClearMask16",
        at::CLEAR_MASK_32 => "sceKernelAtomicClearMask32",
        at::CLEAR_MASK_8 => "sceKernelAtomicClearMask8",
        at::COMPARE_AND_SET_16 => "sceKernelAtomicCompareAndSet16",
        at::COMPARE_AND_SET_32 => "sceKernelAtomicCompareAndSet32",
        at::COMPARE_AND_SET_8 => "sceKernelAtomicCompareAndSet8",
        at::GET_AND_ADD_16 => "sceKernelAtomicGetAndAdd16",
        at::GET_AND_ADD_32 => "sceKernelAtomicGetAndAdd32",
        at::GET_AND_ADD_8 => "sceKernelAtomicGetAndAdd8",
        at::GET_AND_AND_16 => "sceKernelAtomicGetAndAnd16",
        at::GET_AND_AND_32 => "sceKernelAtomicGetAndAnd32",
        at::GET_AND_AND_8 => "sceKernelAtomicGetAndAnd8",
        at::GET_AND_CLEAR_16 => "sceKernelAtomicGetAndClear16",
        at::GET_AND_CLEAR_32 => "sceKernelAtomicGetAndClear32",
        at::GET_AND_CLEAR_8 => "sceKernelAtomicGetAndClear8",
        at::GET_AND_OR_16 => "sceKernelAtomicGetAndOr16",
        at::GET_AND_OR_32 => "sceKernelAtomicGetAndOr32",
        at::GET_AND_OR_8 => "sceKernelAtomicGetAndOr8",
        at::GET_AND_SET_16 => "sceKernelAtomicGetAndSet16",
        at::GET_AND_SET_32 => "sceKernelAtomicGetAndSet32",
        at::GET_AND_SET_8 => "sceKernelAtomicGetAndSet8",
        at::GET_AND_SUB_16 => "sceKernelAtomicGetAndSub16",
        at::GET_AND_SUB_32 => "sceKernelAtomicGetAndSub32",
        at::GET_AND_SUB_8 => "sceKernelAtomicGetAndSub8",
        at::GET_AND_XOR_16 => "sceKernelAtomicGetAndXor16",
        at::GET_AND_XOR_32 => "sceKernelAtomicGetAndXor32",
        at::GET_AND_XOR_8 => "sceKernelAtomicGetAndXor8",
        at::OR_AND_GET_16 => "sceKernelAtomicOrAndGet16",
        at::OR_AND_GET_32 => "sceKernelAtomicOrAndGet32",
        at::OR_AND_GET_8 => "sceKernelAtomicOrAndGet8",
        at::SET_16 => "sceKernelAtomicSet16",
        at::SET_32 => "sceKernelAtomicSet32",
        at::SET_8 => "sceKernelAtomicSet8",
        at::SUB_AND_GET_16 => "sceKernelAtomicSubAndGet16",
        at::SUB_AND_GET_32 => "sceKernelAtomicSubAndGet32",
        at::SUB_AND_GET_8 => "sceKernelAtomicSubAndGet8",
        at::XOR_AND_GET_16 => "sceKernelAtomicXorAndGet16",
        at::XOR_AND_GET_32 => "sceKernelAtomicXorAndGet32",
        at::XOR_AND_GET_8 => "sceKernelAtomicXorAndGet8",
        tm::UNREGISTER_THREAD_EVENT_HANDLER => "sceKernelUnregisterThreadEventHandler",
        tm::CHANGE_THREAD_CPU_AFFINITY_MASK => "sceKernelChangeThreadCpuAffinityMask",
        tm::GET_THREAD_CPU_AFFINITY_MASK => "sceKernelGetThreadCpuAffinityMask",
        tm::CLOSE_SEMA => "sceKernelCloseSema",
        tm::CLOSE_EVENT_FLAG => "sceKernelCloseEventFlag",
        tm::CHANGE_THREAD_VFP_EXCEPTION => "sceKernelChangeThreadVfpException",
        s::FREE_MEM_BLOCK => "sceKernelFreeMemBlock",
        d::WAIT_VBLANK_START_MULTI => "sceDisplayWaitVblankStartMulti",
        d::WAIT_VBLANK_START => "sceDisplayWaitVblankStart",
        d::WAIT_SET_FRAME_BUF => "sceDisplayWaitSetFrameBuf",
        d::WAIT_SET_FRAME_BUF_MULTI => "sceDisplayWaitSetFrameBufMulti",
        d::WAIT_SET_FRAME_BUF_CB => "sceDisplayWaitSetFrameBufCB",
        d::WAIT_SET_FRAME_BUF_MULTI_CB => "sceDisplayWaitSetFrameBufMultiCB",
        d::WAIT_VBLANK_START_CB => "sceDisplayWaitVblankStartCB",
        d::WAIT_VBLANK_START_MULTI_CB => "sceDisplayWaitVblankStartMultiCB",
        lk::UNKNOWN_023EAA62 => "SceLibKernel_023EAA62",
        // Offline services: screenshot, trophy, Np inits, location/motion/power/net.
        sv::SCREENSHOT_DISABLE => "sceScreenShotDisable",
        sv::SCREENSHOT_ENABLE => "sceScreenShotEnable",
        sv::SCREENSHOT_SET_PARAM => "sceScreenShotSetParam",
        sv::SCREENSHOT_SET_OVERLAY_IMAGE => "sceScreenShotSetOverlayImage",
        sv::NP_TROPHY_INIT => "sceNpTrophyInit",
        sv::NP_TROPHY_TERM => "sceNpTrophyTerm",
        sv::NP_TROPHY_CREATE_CONTEXT => "sceNpTrophyCreateContext",
        sv::NP_TROPHY_DESTROY_CONTEXT => "sceNpTrophyDestroyContext",
        sv::NP_TROPHY_CREATE_HANDLE => "sceNpTrophyCreateHandle",
        sv::NP_TROPHY_DESTROY_HANDLE => "sceNpTrophyDestroyHandle",
        sv::NP_TROPHY_ABORT_HANDLE => "sceNpTrophyAbortHandle",
        sv::NP_TROPHY_GET_GAME_INFO => "sceNpTrophyGetGameInfo",
        sv::NP_TROPHY_GET_GAME_ICON => "sceNpTrophyGetGameIcon",
        sv::NP_TROPHY_GET_GROUP_INFO => "sceNpTrophyGetGroupInfo",
        sv::NP_TROPHY_GET_GROUP_ICON => "sceNpTrophyGetGroupIcon",
        sv::NP_TROPHY_GET_TROPHY_INFO => "sceNpTrophyGetTrophyInfo",
        sv::NP_TROPHY_GET_TROPHY_ICON => "sceNpTrophyGetTrophyIcon",
        sv::NP_TROPHY_GET_TROPHY_UNLOCK_STATE => "sceNpTrophyGetTrophyUnlockState",
        sv::NP_TROPHY_UNLOCK_TROPHY => "sceNpTrophyUnlockTrophy",
        sv::NP_ACTIVITY_INIT => "sceNpActivityInit",
        sv::NP_AUTH_INIT => "sceNpAuthInit",
        sv::NP_LOOKUP_INIT => "sceNpLookupInit",
        sv::NP_TUS_INIT => "sceNpTusInit",
        sv::NP_MESSAGE_INIT_WITH_PARAM => "sceNpMessageInitWithParam",
        sv::NP_MESSAGE_TERM => "sceNpMessageTerm",
        sv::MP4_OPEN_FILE => "sceMp4OpenFile",
        sv::MP4_START_FILE_STREAMING => "sceMp4StartFileStreaming",
        sv::MP4_CLOSE_FILE => "sceMp4CloseFile",
        sv::MP4_RELEASE_BUFFER_7B4832FE => "sceMp4(unnamed 0x7b4832fe, buffer release)",
        sv::MP4_GET_NEXT_UNIT_8BE0E3D3 => "sceMp4(unnamed 0x8be0e3d3, stream info)",
        sv::MP4_GET_STREAM_INFO => "sceMp4GetStreamInfo",
        sv::MP4_STOP_FILE_STREAMING_C05DFF01 => "sceMp4(unnamed 0xc05dff01, stop streaming)",
        sv::MP4_ENABLE_STREAM_609E57AD => "sceMp4(unnamed 0x609e57ad, enable stream)",
        sv::MP4_GET_NEXT_SYNC_UNIT => "sceMp4GetNextSyncUnit",
        sv::MP4_GET_PREV_SYNC_UNIT => "sceMp4GetPrevSyncUnit",
        sv::MP4_JUMP_PTS => "sceMp4JumpPTS",
        sv::MP4_PTS_TO_TIME => "sceMp4PTSToTime",
        sv::MP4_TIME_TO_PTS => "sceMp4TimeToPTS",
        sv::MP4_FLUSH_FILE_READER => "sceMp4FlushFileReader",
        sv::MP4_RESUME_FILE_READER_CB91CEBC => "sceMp4(unnamed 0xcb91cebc, resume file reader)",
        sv::MP4_SET_AVAILABLE_BW => "sceMp4SetAvailableBW",
        sv::MP4_GET_AVAILABLE_BW => "sceMp4GetAvailableBW",
        sv::MP4_A870587F => "sceMp4(unnamed 0xa870587f)",
        sv::MP4_RESET_40351E1A => "sceMp4(unnamed 0x40351e1a, reset)",
        sv::MP4_GET_NEXT_UNIT => "sceMp4GetNextUnit",
        sv::MP4_GET_NEXT_UNIT_DATA => "sceMp4GetNextUnitData",
        sv::NP_TERM => "sceNpTerm",
        sv::NP_UNREGISTER_SERVICE_STATE_CALLBACK => "sceNpUnregisterServiceStateCallback",
        sv::NP_BASIC_TERM => "sceNpBasicTerm",
        sv::NP_ACTIVITY_TERM => "sceNpActivityTerm",
        sv::NP_AUTH_TERM => "sceNpAuthTerm",
        sv::NP_LOOKUP_TERM => "sceNpLookupTerm",
        sv::NP_LOOKUP_DELETE_TITLE_CTX => "sceNpLookupDeleteTitleCtx",
        sv::NP_TUS_TERM => "sceNpTusTerm",
        sv::NP_TUS_DELETE_TITLE_CTX => "sceNpTusDeleteTitleCtx",
        sv::NP_SCORE_DELETE_TITLE_CTX => "sceNpScoreDeleteTitleCtx",
        sv::NP_MATCHING2_INIT => "sceNpMatching2Init",
        sv::NP_MATCHING2_TERM => "sceNpMatching2Term",
        sv::NP_MATCHING2_CREATE_CONTEXT => "sceNpMatching2CreateContext",
        sv::NP_MATCHING2_DESTROY_CONTEXT => "sceNpMatching2DestroyContext",
        sv::NP_MATCHING2_CONTEXT_START => "sceNpMatching2ContextStart",
        sv::NP_MATCHING2_CONTEXT_STOP => "sceNpMatching2ContextStop",
        sv::NP_MATCHING2_ABORT_CONTEXT_START => "sceNpMatching2AbortContextStart",
        sv::NP_MATCHING2_REGISTER_CONTEXT_CALLBACK => "sceNpMatching2RegisterContextCallback",
        sv::NP_MATCHING2_REGISTER_ROOM_EVENT_CALLBACK => "sceNpMatching2RegisterRoomEventCallback",
        sv::NP_MATCHING2_REGISTER_ROOM_MESSAGE_CALLBACK => {
            "sceNpMatching2RegisterRoomMessageCallback"
        }
        sv::NP_MATCHING2_SET_DEFAULT_REQUEST_OPT_PARAM => "sceNpMatching2SetDefaultRequestOptParam",
        sv::NP_MATCHING2_GET_SERVER_LOCAL => "sceNpMatching2GetServerLocal",
        sv::NP_MATCHING2_GET_WORLD_INFO_LIST => "sceNpMatching2GetWorldInfoList",
        sv::NP_MATCHING2_SEARCH_ROOM => "sceNpMatching2SearchRoom",
        sv::NP_MATCHING2_CREATE_JOIN_ROOM => "sceNpMatching2CreateJoinRoom",
        sv::NP_MATCHING2_JOIN_ROOM => "sceNpMatching2JoinRoom",
        sv::NP_MATCHING2_SEND_ROOM_MESSAGE => "sceNpMatching2SendRoomMessage",
        sv::NP_SCORE_CREATE_REQUEST => "sceNpScoreCreateRequest",
        sv::NP_SCORE_DELETE_REQUEST => "sceNpScoreDeleteRequest",
        sv::NP_SCORE_ABORT_REQUEST => "sceNpScoreAbortRequest",
        sv::NP_SCORE_RECORD_SCORE => "sceNpScoreRecordScore",
        sv::NP_SCORE_RECORD_SCORE_ASYNC => "sceNpScoreRecordScoreAsync",
        sv::NP_SCORE_GET_RANKING_BY_RANGE => "sceNpScoreGetRankingByRange",
        sv::NP_SCORE_GET_RANKING_BY_RANGE_ASYNC => "sceNpScoreGetRankingByRangeAsync",
        sv::NP_SCORE_GET_RANKING_BY_NP_ID => "sceNpScoreGetRankingByNpId",
        sv::NP_SCORE_GET_RANKING_BY_NP_ID_ASYNC => "sceNpScoreGetRankingByNpIdAsync",
        sv::NP_SCORE_POLL_ASYNC => "sceNpScorePollAsync",
        sv::HTTP_TERM => "sceHttpTerm",
        sv::SSL_TERM => "sceSslTerm",
        sv::NET_TERM => "sceNetTerm",
        sv::NET_CTL_TERM => "sceNetCtlTerm",
        sv::NET_CTL_INET_UNREGISTER_CALLBACK => "sceNetCtlInetUnregisterCallback",
        sv::NETCTL_ADHOC_UNREGISTER_CALLBACK => "sceNetCtlAdhocUnregisterCallback",
        sv::SYSMODULE_UNLOAD_MODULE => "sceSysmoduleUnloadModule",
        sv::APPUTIL_SHUTDOWN => "sceAppUtilShutdown",
        sv::NP_COMMERCE2_INIT => "sceNpCommerce2Init",
        sv::NP_SNS_FACEBOOK_INIT => "sceNpSnsFacebookInit",
        sv::LOCATION_INIT => "sceLocationInit",
        sv::MOTION_START_SAMPLING => "sceMotionStartSampling",
        sv::MOTION_MAGNETOMETER_ON => "sceMotionMagnetometerOn",
        sv::MOTION_MAGNETOMETER_OFF => "sceMotionMagnetometerOff",
        sv::MOTION_GET_MAGNETOMETER_STATE => "sceMotionGetMagnetometerState",
        sv::MOTION_GET_SENSOR_STATE => "sceMotionGetSensorState",
        sv::MOTION_RESET => "sceMotionReset",
        sv::MOTION_STOP_SAMPLING => "sceMotionStopSampling",
        sv::NETCTL_ADHOC_REGISTER_CALLBACK => "sceNetCtlAdhocRegisterCallback",
        sv::NETCTL_ADHOC_GET_IN_ADDR => "sceNetCtlAdhocGetInAddr",
        sv::NETCTL_ADHOC_GET_STATE => "sceNetCtlAdhocGetState",
        sv::NETCTL_ADHOC_GET_PEER_LIST => "sceNetCtlAdhocGetPeerList",
        sv::NETCTL_ADHOC_DISCONNECT => "sceNetCtlAdhocDisconnect",
        sv::ADHOC_MATCHING_INIT => "sceNetAdhocMatchingInit",
        sv::ADHOC_MATCHING_CREATE => "sceNetAdhocMatchingCreate",
        sv::ADHOC_MATCHING_START => "sceNetAdhocMatchingStart",
        sv::ADHOC_MATCHING_STOP => "sceNetAdhocMatchingStop",
        sv::ADHOC_MATCHING_DELETE => "sceNetAdhocMatchingDelete",
        sv::ADHOC_MATCHING_SELECT_TARGET => "sceNetAdhocMatchingSelectTarget",
        sv::POWER_SET_CONFIGURATION_MODE => "scePowerSetConfigurationMode",
        sv::POWER_SET_ARM_CLOCK => "scePowerSetArmClockFrequency",
        sv::POWER_SET_BUS_CLOCK => "scePowerSetBusClockFrequency",
        sv::POWER_SET_GPU_CLOCK => "scePowerSetGpuClockFrequency",
        sv::POWER_SET_GPU_XBAR_CLOCK => "scePowerSetGpuXbarClockFrequency",
        sv::POWER_GET_ARM_CLOCK => "scePowerGetArmClockFrequency",
        sv::POWER_GET_BUS_CLOCK => "scePowerGetBusClockFrequency",
        sv::POWER_GET_GPU_CLOCK => "scePowerGetGpuClockFrequency",
        sv::POWER_GET_GPU_XBAR_CLOCK => "scePowerGetGpuXbarClockFrequency",
        sv::POWER_IS_POWER_ONLINE => "scePowerIsPowerOnline",
        sv::POWER_IS_BATTERY_EXIST => "scePowerIsBatteryExist",
        sv::POWER_IS_BATTERY_CHARGING => "scePowerIsBatteryCharging",
        sv::POWER_IS_LOW_BATTERY => "scePowerIsLowBattery",
        sv::POWER_IS_SUSPEND_REQUIRED => "scePowerIsSuspendRequired",
        sv::POWER_GET_BATTERY_LIFE_PERCENT => "scePowerGetBatteryLifePercent",
        sv::POWER_SET_USING_WIRELESS => "scePowerSetUsingWireless",
        sv::POWER_GET_USING_WIRELESS => "scePowerGetUsingWireless",
        sv::COMMON_DIALOG_SET_CONFIG_PARAM => "sceCommonDialogSetConfigParam",
        sv::COMMON_DIALOG_IS_RUNNING => "sceCommonDialogIsRunning",
        // SceCommonDialog lifecycle. These all had dispatch arms already; without a name
        // each the link-time coverage report counted them as MISSING, which is how a
        // "22 unhandled dialog calls" list came to include calls that were implemented.
        sv::COMMON_DIALOG_UPDATE => "sceCommonDialogUpdate",
        sv::MSG_DIALOG_INIT => "sceMsgDialogInit",
        sv::MSG_DIALOG_GET_STATUS => "sceMsgDialogGetStatus",
        sv::MSG_DIALOG_CLOSE => "sceMsgDialogClose",
        sv::NP_PROFILE_DIALOG_INIT => "sceNpProfileDialogInit",
        sv::NP_PROFILE_DIALOG_GET_STATUS => "sceNpProfileDialogGetStatus",
        sv::NP_PROFILE_DIALOG_GET_RESULT => "sceNpProfileDialogGetResult",
        sv::NP_PROFILE_DIALOG_ABORT => "sceNpProfileDialogAbort",
        sv::NP_PROFILE_DIALOG_TERM => "sceNpProfileDialogTerm",
        sv::PHOTO_IMPORT_DIALOG_INIT => "scePhotoImportDialogInit",
        sv::PHOTO_IMPORT_DIALOG_GET_STATUS => "scePhotoImportDialogGetStatus",
        sv::PHOTO_IMPORT_DIALOG_GET_RESULT => "scePhotoImportDialogGetResult",
        sv::PHOTO_IMPORT_DIALOG_TERM => "scePhotoImportDialogTerm",
        sv::CAMERA_IMPORT_DIALOG_INIT => "sceCameraImportDialogInit",
        sv::CAMERA_IMPORT_DIALOG_GET_STATUS => "sceCameraImportDialogGetStatus",
        sv::CAMERA_IMPORT_DIALOG_GET_RESULT => "sceCameraImportDialogGetResult",
        sv::CAMERA_IMPORT_DIALOG_TERM => "sceCameraImportDialogTerm",
        sv::MSG_DIALOG_GET_RESULT => "sceMsgDialogGetResult",
        sv::MSG_DIALOG_ABORT => "sceMsgDialogAbort",
        sv::MSG_DIALOG_TERM => "sceMsgDialogTerm",
        sv::NET_CHECK_DIALOG_INIT => "sceNetCheckDialogInit",
        sv::NET_CHECK_DIALOG_GET_STATUS => "sceNetCheckDialogGetStatus",
        sv::NET_CHECK_DIALOG_GET_RESULT => "sceNetCheckDialogGetResult",
        sv::NET_CHECK_DIALOG_TERM => "sceNetCheckDialogTerm",
        sv::MSG_DIALOG_PROGRESS_BAR_INC => "sceMsgDialogProgressBarInc",
        sv::MSG_DIALOG_PROGRESS_BAR_SET_MSG => "sceMsgDialogProgressBarSetMsg",
        sv::MSG_DIALOG_PROGRESS_BAR_SET_VALUE => "sceMsgDialogProgressBarSetValue",
        sv::SAVEDATA_DIALOG_PROGRESS_BAR_INC => "sceSaveDataDialogProgressBarInc",
        sv::SAVEDATA_DIALOG_PROGRESS_BAR_SET_VALUE => "sceSaveDataDialogProgressBarSetValue",
        sv::NET_CHECK_DIALOG_ABORT => "sceNetCheckDialogAbort",
        sv::NP_FRIEND_LIST_DIALOG_ABORT => "sceNpFriendListDialogAbort",
        sv::NP_SNS_FACEBOOK_DIALOG_ABORT => "sceNpSnsFacebookDialogAbort",
        sv::NP_SNS_FACEBOOK_DIALOG_TERM => "sceNpSnsFacebookDialogTerm",
        sv::NP_TROPHY_SETUP_DIALOG_ABORT => "sceNpTrophySetupDialogAbort",
        sv::SAVEDATA_DIALOG_INIT => "sceSaveDataDialogInit",
        sv::SAVEDATA_DIALOG_GET_STATUS => "sceSaveDataDialogGetStatus",
        sv::SAVEDATA_DIALOG_GET_SUB_STATUS => "sceSaveDataDialogGetSubStatus",
        sv::SAVEDATA_DIALOG_GET_RESULT => "sceSaveDataDialogGetResult",
        sv::SAVEDATA_DIALOG_CONTINUE => "sceSaveDataDialogContinue",
        sv::SAVEDATA_DIALOG_FINISH => "sceSaveDataDialogFinish",
        sv::SAVEDATA_DIALOG_SUB_CLOSE => "sceSaveDataDialogSubClose",
        sv::SAVEDATA_DIALOG_TERM => "sceSaveDataDialogTerm",
        sv::NP_MESSAGE_DIALOG_INIT => "sceNpMessageDialogInit",
        sv::NP_MESSAGE_DIALOG_GET_STATUS => "sceNpMessageDialogGetStatus",
        sv::NP_MESSAGE_DIALOG_GET_RESULT => "sceNpMessageDialogGetResult",
        sv::NP_MESSAGE_DIALOG_ABORT => "sceNpMessageDialogAbort",
        sv::NP_MESSAGE_DIALOG_TERM => "sceNpMessageDialogTerm",
        sv::NP_TROPHY_SETUP_DIALOG_INIT => "sceNpTrophySetupDialogInit",
        sv::NP_TROPHY_SETUP_DIALOG_GET_STATUS => "sceNpTrophySetupDialogGetStatus",
        sv::NP_TROPHY_SETUP_DIALOG_TERM => "sceNpTrophySetupDialogTerm",
        sv::STORE_CHECKOUT_DIALOG_INIT => "sceStoreCheckoutDialogInit",
        sv::STORE_CHECKOUT_DIALOG_GET_STATUS => "sceStoreCheckoutDialogGetStatus",
        sv::STORE_CHECKOUT_DIALOG_GET_RESULT => "sceStoreCheckoutDialogGetResult",
        sv::STORE_CHECKOUT_DIALOG_TERM => "sceStoreCheckoutDialogTerm",
        sv::NP_SNS_FACEBOOK_DIALOG_INIT => "sceNpSnsFacebookDialogInit",
        sv::NP_SNS_FACEBOOK_DIALOG_GET_STATUS => "sceNpSnsFacebookDialogGetStatus",
        sv::NP_SNS_FACEBOOK_DIALOG_GET_RESULT_LONG_TOKEN => {
            "sceNpSnsFacebookDialogGetResultLongToken"
        }
        sv::IME_DIALOG_INIT => "sceImeDialogInit",
        sv::IME_DIALOG_GET_STATUS => "sceImeDialogGetStatus",
        sv::IME_DIALOG_GET_RESULT => "sceImeDialogGetResult",
        sv::IME_DIALOG_ABORT => "sceImeDialogAbort",
        sv::IME_DIALOG_TERM => "sceImeDialogTerm",
        sv::NP_TROPHY_SETUP_DIALOG_GET_RESULT => "sceNpTrophySetupDialogGetResult",
        sv::NEAR_UTIL_UNKNOWN_A412E9CA => "SceNearUtil_A412E9CA",
        sv::NEAR_UTIL_UNKNOWN_49A97D5F => "SceNearUtil_49A97D5F",
        sv::NEAR_UTIL_UNKNOWN_1AA394BA => "SceNearUtil_1AA394BA",
        sv::NEAR_UTIL_UNKNOWN_1AE3EC1C => "SceNearUtil_1AE3EC1C",
        sv::NEAR_UTIL_UNKNOWN_69EE6FB3 => "SceNearUtil_69EE6FB3",
        sv::NEAR_UTIL_UNKNOWN_76C4807C => "SceNearUtil_76C4807C",
        sv::NEAR_UTIL_UNKNOWN_8095FDEF => "SceNearUtil_8095FDEF",
        sv::NEAR_UTIL_UNKNOWN_88540CEC => "SceNearUtil_88540CEC",
        sv::NEAR_UTIL_UNKNOWN_9B3F2DCE => "SceNearUtil_9B3F2DCE",
        sv::NEAR_UTIL_UNKNOWN_9FB9277B => "SceNearUtil_9FB9277B",
        sv::NEAR_UTIL_UNKNOWN_BF2BBE1F => "SceNearUtil_BF2BBE1F",
        sv::NEAR_UTIL_UNKNOWN_CA742B97 => "SceNearUtil_CA742B97",
        sv::NEAR_UTIL_UNKNOWN_E608000B => "SceNearUtil_E608000B",

        // --- kernel core -----------------------------------------------------
        s::SET_GPO => "sceKernelSetGPO",
        lk::GET_THREAD_INFO => "sceKernelGetThreadInfo",
        lk::GET_SEMA_INFO => "sceKernelGetSemaInfo",
        lk::GET_MUTEX_INFO => "sceKernelGetMutexInfo",
        lk::WAIT_SIGNAL => "sceKernelWaitSignal",
        lk::WAIT_SEMA_CB => "sceKernelWaitSemaCB",
        lk::WAIT_THREAD_END_CB => "sceKernelWaitThreadEndCB",
        lk::GET_PROCESS_TIME_LOW => "sceKernelGetProcessTimeLow",
        lk::GET_OPEN_PS_ID => "sceKernelGetOpenPsId",
        lk::GET_MODULE_INFO_BY_ADDR => "sceKernelGetModuleInfoByAddr",
        lk::CALL_MODULE_EXIT => "sceKernelCallModuleExit",
        lk::AEABI_IDIV0 => "__sce_aeabi_idiv0",
        lk::AEABI_LDIV0 => "__sce_aeabi_ldiv0",
        lk::IO_CHSTAT => "sceIoChstat",
        lk::IO_DEVCTL => "sceIoDevctl",
        lk::IO_IOCTL => "sceIoIoctl",
        lk::IO_RENAME => "sceIoRename",
        lk::IO_RMDIR => "sceIoRmdir",
        lk::IO_SYNC => "sceIoSync",
        io::IO_SYNC_BY_FD => "sceIoSyncByFd",
        sy::OPEN_SEMA => "sceKernelOpenSema",
        tm::CHANGE_THREAD_PRIORITY => "sceKernelChangeThreadPriority",
        tm::CHANGE_THREAD_PRIORITY2 => "sceKernelChangeThreadPriority2",
        tm::GET_THREAD_CPU_AFFINITY_MASK2 => "sceKernelGetThreadCpuAffinityMask2",
        tm::DELAY_THREAD_CB => "sceKernelDelayThreadCB",
        tm::SEND_SIGNAL => "sceKernelSendSignal",
        pm::LIBC_GETTIMEOFDAY => "sceKernelLibcGettimeofday",
        pm::CALL_ABORT_HANDLER => "sceKernelCallAbortHandler",
        d::GET_VCOUNT => "sceDisplayGetVcount",
        d::GET_REFRESH_RATE => "sceDisplayGetRefreshRate",
        dbg::ASSERTION_HANDLER => "sceDbgAssertionHandler",
        dbg::LOGGING_HANDLER => "sceDbgLoggingHandler",

        // --- SceFios2Kernel ---------------------------------------------------
        fios2::OVERLAY_ADD => "_sceFiosKernelOverlayAdd",
        fios2::OVERLAY_ADD_FOR_PROCESS => "_sceFiosKernelOverlayAddForProcess",
        fios2::OVERLAY_MODIFY => "_sceFiosKernelOverlayModify",
        fios2::OVERLAY_MODIFY_FOR_PROCESS => "_sceFiosKernelOverlayModifyForProcess",
        fios2::OVERLAY_REMOVE => "_sceFiosKernelOverlayRemove",
        fios2::OVERLAY_REMOVE_FOR_PROCESS => "_sceFiosKernelOverlayRemoveForProcess",
        fios2::OVERLAY_GET_INFO => "_sceFiosKernelOverlayGetInfo",
        fios2::OVERLAY_GET_INFO_FOR_PROCESS => "_sceFiosKernelOverlayGetInfoForProcess",
        fios2::OVERLAY_GET_LIST => "_sceFiosKernelOverlayGetList",
        fios2::OVERLAY_RESOLVE_SYNC => "_sceFiosKernelOverlayResolveSync",
        fios2::OVERLAY_RESOLVE_WITH_RANGE_SYNC => "_sceFiosKernelOverlayResolveWithRangeSync",
        fios2::OVERLAY_GET_RECOMMENDED_SCHEDULER => "_sceFiosKernelOverlayGetRecommendedScheduler",
        fios2::OVERLAY_THREAD_IS_DISABLED => "_sceFiosKernelOverlayThreadIsDisabled",
        fios2::OVERLAY_THREAD_SET_DISABLED => "_sceFiosKernelOverlayThreadSetDisabled",
        fios2::DH_OPEN_SYNC => "_sceFiosKernelOverlayDHOpenSync",
        fios2::DH_READ_SYNC => "_sceFiosKernelOverlayDHReadSync",
        fios2::DH_STAT_SYNC => "_sceFiosKernelOverlayDHStatSync",
        fios2::DH_CHSTAT_SYNC => "_sceFiosKernelOverlayDHChstatSync",
        fios2::DH_SYNC_SYNC => "_sceFiosKernelOverlayDHSyncSync",
        fios2::DH_CLOSE_SYNC => "_sceFiosKernelOverlayDHCloseSync",

        // --- the imports a baseball title brought in --------------------------
        // One title's link-time inventory named fifty NIDs with no handler; these are
        // them, grouped as they arrived. Nothing here is title-specific - each is a
        // published entry point of a library this engine already models.
        g::SHADER_PATCHER_SET_USER_DATA => "sceGxmShaderPatcherSetUserData",
        g::SHADER_PATCHER_GET_USER_DATA => "sceGxmShaderPatcherGetUserData",
        g::WAIT_EVENT => "sceGxmWaitEvent",
        g::SET_BACK_STENCIL_REF => "sceGxmSetBackStencilRef",
        g::PROGRAM_IS_FRAG_COLOR_USED => "sceGxmProgramIsFragColorUsed",
        g::PROGRAM_IS_DISCARD_USED => "sceGxmProgramIsDiscardUsed",
        g::PROGRAM_IS_DEPTH_REPLACE_USED => "sceGxmProgramIsDepthReplaceUsed",
        g::TEXTURE_SET_LOD_MIN => "sceGxmTextureSetLodMin",
        g::TEXTURE_GET_LOD_MIN => "sceGxmTextureGetLodMin",
        g::TEXTURE_SET_MIPMAP_COUNT => "sceGxmTextureSetMipmapCount",
        g::TEXTURE_SET_STRIDE => "sceGxmTextureSetStride",
        g::TEXTURE_SET_WIDTH => "sceGxmTextureSetWidth",
        g::TEXTURE_SET_HEIGHT => "sceGxmTextureSetHeight",
        g::TEXTURE_SET_WIDTH_INTERNAL => "_sceGxmTextureSetWidth",
        g::TEXTURE_SET_HEIGHT_INTERNAL => "_sceGxmTextureSetHeight",
        g::TEXTURE_GET_NORMALIZE_MODE => "sceGxmTextureGetNormalizeMode",
        g::TEXTURE_SET_NORMALIZE_MODE => "sceGxmTextureSetNormalizeMode",
        g::TEXTURE_VALIDATE => "sceGxmTextureValidate",
        g::DEPTH_STENCIL_SURFACE_GET_BACKGROUND_DEPTH => {
            "sceGxmDepthStencilSurfaceGetBackgroundDepth"
        }
        g::DEPTH_STENCIL_SURFACE_GET_BACKGROUND_MASK => {
            "sceGxmDepthStencilSurfaceGetBackgroundMask"
        }
        g::DEPTH_STENCIL_SURFACE_GET_BACKGROUND_STENCIL => {
            "sceGxmDepthStencilSurfaceGetBackgroundStencil"
        }
        g::DEPTH_STENCIL_SURFACE_GET_FORCE_LOAD_MODE => "sceGxmDepthStencilSurfaceGetForceLoadMode",
        g::DEPTH_STENCIL_SURFACE_GET_FORCE_STORE_MODE => {
            "sceGxmDepthStencilSurfaceGetForceStoreMode"
        }
        g::DEPTH_STENCIL_SURFACE_GET_FORMAT => "sceGxmDepthStencilSurfaceGetFormat",
        g::DEPTH_STENCIL_SURFACE_GET_STRIDE_IN_SAMPLES => {
            "sceGxmDepthStencilSurfaceGetStrideInSamples"
        }
        g::DEPTH_STENCIL_SURFACE_IS_ENABLED => "sceGxmDepthStencilSurfaceIsEnabled",
        g::DEPTH_STENCIL_SURFACE_SET_BACKGROUND_MASK => {
            "sceGxmDepthStencilSurfaceSetBackgroundMask"
        }
        g::PROGRAM_PARAMETER_IS_SAMPLER_CUBE => "sceGxmProgramParameterIsSamplerCube",
        g::CREATE_DEFERRED_CONTEXT => "sceGxmCreateDeferredContext",
        g::DESTROY_DEFERRED_CONTEXT => "sceGxmDestroyDeferredContext",
        g::BEGIN_COMMAND_LIST => "sceGxmBeginCommandList",
        g::END_COMMAND_LIST => "sceGxmEndCommandList",
        g::EXECUTE_COMMAND_LIST => "sceGxmExecuteCommandList",
        g::SET_DEFERRED_CONTEXT_VDM_BUFFER => "sceGxmSetDeferredContextVdmBuffer",
        g::SET_DEFERRED_CONTEXT_VERTEX_BUFFER => "sceGxmSetDeferredContextVertexBuffer",
        g::SET_DEFERRED_CONTEXT_FRAGMENT_BUFFER => "sceGxmSetDeferredContextFragmentBuffer",
        g::GET_DEFERRED_CONTEXT_VDM_BUFFER => "sceGxmGetDeferredContextVdmBuffer",
        g::GET_DEFERRED_CONTEXT_VERTEX_BUFFER => "sceGxmGetDeferredContextVertexBuffer",
        g::GET_DEFERRED_CONTEXT_FRAGMENT_BUFFER => "sceGxmGetDeferredContextFragmentBuffer",
        g::PUSH_USER_MARKER => "sceGxmPushUserMarker",
        g::POP_USER_MARKER => "sceGxmPopUserMarker",
        g::SET_USER_MARKER => "sceGxmSetUserMarker",
        d::GET_FRAME_BUF => "sceDisplayGetFrameBuf",
        tm::CHECK_CALLBACK => "sceKernelCheckCallback",
        tm::CREATE_CALLBACK => "sceKernelCreateCallback",
        tm::CLEAR_EVENT => "sceKernelClearEvent",
        tm::DELETE_CALLBACK => "sceKernelDeleteCallback",
        tm::NOTIFY_CALLBACK => "sceKernelNotifyCallback",
        tm::CANCEL_CALLBACK => "sceKernelCancelCallback",
        tm::GET_CALLBACK_COUNT => "sceKernelGetCallbackCount",
        d::REGISTER_VBLANK_START_CALLBACK => "sceDisplayRegisterVblankStartCallback",
        d::UNREGISTER_VBLANK_START_CALLBACK => "sceDisplayUnregisterVblankStartCallback",
        nt::SOCKET_ABORT => "sceNetSocketAbort",
        nt::EPOLL_WAIT_CB => "sceNetEpollWaitCB",
        http::SET_COOKIE_ENABLED => "sceHttpSetCookieEnabled",
        http::GET_COOKIE_ENABLED => "sceHttpGetCookieEnabled",
        http::SET_COOKIE_RECV_CALLBACK => "sceHttpSetCookieRecvCallback",
        http::GET_COOKIE => "sceHttpGetCookie",
        sv::RTC_PARSE_RFC3339 => "sceRtcParseRFC3339",
        sv::SYSTEM_GESTURE_GET_TOUCH_EVENT_BY_EVENT_ID => "sceSystemGestureGetTouchEventByEventID",
        sv::NET_CTL_GET_NAT_INFO => "sceNetCtlGetNatInfo",
        sv::ADHOC_MATCHING_TERM => "sceNetAdhocMatchingTerm",
        sv::ADHOC_MATCHING_CANCEL_TARGET => "sceNetAdhocMatchingCancelTarget",
        sv::ADHOC_MATCHING_SEND_DATA => "sceNetAdhocMatchingSendData",
        sv::ADHOC_MATCHING_GET_MEMBERS => "sceNetAdhocMatchingGetMembers",
        sv::ADHOC_MATCHING_SET_HELLO_OPT => "sceNetAdhocMatchingSetHelloOpt",
        sv::APPUTIL_STORE_BROWSE => "sceAppUtilStoreBrowse",
        sv::APPUTIL_BGDL_GET_STATUS => "sceAppUtilBgdlGetStatus",
        sv::NP_BASIC_SEND_IN_GAME_DATA_MESSAGE => "sceNpBasicSendInGameDataMessage",
        sv::NP_MANAGER_GET_CACHED_PARAM => "sceNpManagerGetCachedParam",
        sv::NP_LOOKUP_NP_ID_ASYNC => "sceNpLookupNpIdAsync",
        sv::NP_MESSAGE_INIT => "sceNpMessageInit",
        sv::NP_MESSAGE_GET_ATTACHED_DATA => "sceNpMessageGetAttachedData",
        sv::NP_MESSAGE_SET_ATTACHED_DATA_USED_FLAG => "sceNpMessageSetAttachedDataUsedFlag",
        sv::SAVEDATA_DIALOG_ABORT => "sceSaveDataDialogAbort",
        sv::NP_FRIEND_LIST_DIALOG_INIT => "sceNpFriendListDialogInit",
        sv::NP_FRIEND_LIST_DIALOG_GET_STATUS => "sceNpFriendListDialogGetStatus",
        sv::NP_FRIEND_LIST_DIALOG_GET_RESULT => "sceNpFriendListDialogGetResult",
        sv::NP_FRIEND_LIST_DIALOG_TERM => "sceNpFriendListDialogTerm",
        sv::NET_CHECK_DIALOG_GET_PS3_CONNECT_INFO => "sceNetCheckDialogGetPS3ConnectInfo",
        sv::NP_COMMERCE2_TERM => "sceNpCommerce2Term",
        sv::NP_COMMERCE2_DESTROY_CTX => "sceNpCommerce2DestroyCtx",
        sv::NP_COMMERCE2_DESTROY_REQ => "sceNpCommerce2DestroyReq",
        sv::NP_COMMERCE2_DESTROY_GET_PRODUCT_INFO_RESULT => {
            "sceNpCommerce2DestroyGetProductInfoResult"
        }
        sv::NP_COMMERCE2_INIT_GET_PRODUCT_INFO_RESULT => "sceNpCommerce2InitGetProductInfoResult",
        sv::NP_COMMERCE2_INIT_GET_PRODUCT_INFO_LIST_RESULT => {
            "sceNpCommerce2InitGetProductInfoListResult"
        }
        sv::NP_COMMERCE2_GET_SESSION_INFO => "sceNpCommerce2GetSessionInfo",
        sv::NP_COMMERCE2_GET_PRODUCT_INFO_CREATE_REQ => "sceNpCommerce2GetProductInfoCreateReq",
        sv::NP_COMMERCE2_GET_PRODUCT_INFO_START => "sceNpCommerce2GetProductInfoStart",
        sv::NP_COMMERCE2_GET_PRODUCT_INFO_GET_RESULT => "sceNpCommerce2GetProductInfoGetResult",
        sv::NP_COMMERCE2_GET_PRODUCT_INFO_LIST_CREATE_REQ => {
            "sceNpCommerce2GetProductInfoListCreateReq"
        }
        sv::NP_COMMERCE2_GET_PRODUCT_INFO_LIST_START => "sceNpCommerce2GetProductInfoListStart",
        sv::NP_COMMERCE2_GET_PRODUCT_INFO_LIST_GET_RESULT => {
            "sceNpCommerce2GetProductInfoListGetResult"
        }
        sv::NP_COMMERCE2_GET_GAME_PRODUCT_INFO => "sceNpCommerce2GetGameProductInfo",
        sv::NP_COMMERCE2_GET_GAME_PRODUCT_INFO_FROM_GET_PRODUCT_INFO_LIST_RESULT => {
            "sceNpCommerce2GetGameProductInfoFromGetProductInfoListResult"
        }
        sv::NP_COMMERCE2_GET_GAME_SKU_INFO_FROM_GAME_PRODUCT_INFO => {
            "sceNpCommerce2GetGameSkuInfoFromGameProductInfo"
        }
        sv::NP_COMMERCE2_GET_PRICE => "sceNpCommerce2GetPrice",
        s::GET_FREE_MEMORY_SIZE => "sceKernelGetFreeMemorySize",
        lk::GET_RW_LOCK_INFO => "sceKernelGetRWLockInfo",
        lk::BACKTRACE_SELF => "sceKernelBacktraceSelf",
        lk::CANCEL_MSG_PIPE => "sceKernelCancelMsgPipe",
        sv::RTC_FORMAT_RFC2822_LOCAL_TIME => "sceRtcFormatRFC2822LocalTime",
        nt::GET_STATISTICS_INFO => "sceNetGetStatisticsInfo",
        nt::SHOW_IFCONFIG => "sceNetShowIfconfig",
        nt::SHOW_ROUTE => "sceNetShowRoute",
        http::GET_MEMORY_POOL_STATS => "sceHttpGetMemoryPoolStats",
        http::SSL_GET_MEMORY_POOL_STATS => "sceSslGetMemoryPoolStats",
        sv::APP_MGR_SET_NETWORK_DISCONNECTION_WARNING_DIALOG_STATE => {
            "sceAppMgrSetNetworkDisconnectionWarningDialogState"
        }
        sv::SYSTEM_GESTURE_GET_TOUCH_EVENTS => "sceSystemGestureGetTouchEvents",
        sv::SYSTEM_GESTURE_UPDATE_TOUCH_RECOGNIZER_RECTANGLE => {
            "sceSystemGestureUpdateTouchRecognizerRectangle"
        }
        g::MID_SCENE_FLUSH => "sceGxmMidSceneFlush",
        g::BEGIN_SCENE_EX => "sceGxmBeginSceneEx",
        g::TRANSFER_FILL => "sceGxmTransferFill",
        g::PROGRAM_IS_NATIVE_COLOR_USED => "sceGxmProgramIsNativeColorUsed",
        np::NP_BASIC_REGISTER_JOIN_GAME_ACK_HANDLER => "sceNpBasicRegisterJoinGameAckHandler",
        np::NP_BASIC_UNREGISTER_JOIN_GAME_ACK_HANDLER => "sceNpBasicUnregisterJoinGameAckHandler",
        np::NP_BASIC_JOIN_GAME_ACK_RESPONSE_SEND => "sceNpBasicJoinGameAckResponseSend",
        sv::NP_MATCHING2_LEAVE_ROOM => "sceNpMatching2LeaveRoom",
        sv::NP_MATCHING2_GRANT_ROOM_OWNER => "sceNpMatching2GrantRoomOwner",
        sv::NP_MATCHING2_KICKOUT_ROOM_MEMBER => "sceNpMatching2KickoutRoomMember",
        sv::NP_MATCHING2_GET_ROOM_DATA_EXTERNAL_LIST => "sceNpMatching2GetRoomDataExternalList",
        sv::NP_MATCHING2_SET_ROOM_DATA_EXTERNAL => "sceNpMatching2SetRoomDataExternal",
        sv::NP_MATCHING2_SET_ROOM_DATA_INTERNAL => "sceNpMatching2SetRoomDataInternal",
        sv::NP_MATCHING2_SET_ROOM_MEMBER_DATA_INTERNAL => "sceNpMatching2SetRoomMemberDataInternal",
        sv::NP_MATCHING2_REGISTER_SIGNALING_CALLBACK => "sceNpMatching2RegisterSignalingCallback",
        sv::NP_MATCHING2_SIGNALING_GET_CONNECTION_STATUS => {
            "sceNpMatching2SignalingGetConnectionStatus"
        }
        sv::NP_MATCHING2_SIGNALING_GET_CONNECTION_INFO => "sceNpMatching2SignalingGetConnectionInfo",
        sv::NP_MATCHING2_SIGNALING_GET_LOCAL_NET_INFO => "sceNpMatching2SignalingGetLocalNetInfo",
        sv::NP_MATCHING2_GET_MEMORY_INFO => "sceNpMatching2GetMemoryInfo",
        sv::NP_TUS_CREATE_TITLE_CTX => "sceNpTusCreateTitleCtx",
        sv::NP_TUS_GET_DATA_ASYNC => "sceNpTusGetDataAsync",
        sv::NP_TUS_SET_DATA_ASYNC => "sceNpTusSetDataAsync",
        sv::NP_TUS_POLL_ASYNC => "sceNpTusPollAsync",
        sv::NP_TUS_DELETE_REQUEST => "sceNpTusDeleteRequest",
        sv::NP_TUS_ABORT_REQUEST => "sceNpTusAbortRequest",
        au::OUT_GET_REST_SAMPLE => "sceAudioOutGetRestSample",
        rudp::INIT => "sceRudpInit",
        rudp::END => "sceRudpEnd",
        rudp::ENABLE_INTERNAL_IO_THREAD => "sceRudpEnableInternalIOThread",
        rudp::SET_EVENT_HANDLER => "sceRudpSetEventHandler",
        rudp::SET_OPTION => "sceRudpSetOption",
        rudp::GET_OPTION => "sceRudpGetOption",
        rudp::CREATE_CONTEXT => "sceRudpCreateContext",
        rudp::BIND => "sceRudpBind",
        rudp::INITIATE => "sceRudpInitiate",
        rudp::ACTIVATE => "sceRudpActivate",
        rudp::TERMINATE => "sceRudpTerminate",
        rudp::GET_CONTEXT_STATUS => "sceRudpGetContextStatus",
        rudp::GET_STATUS => "sceRudpGetStatus",
        rudp::GET_SIZE_READABLE => "sceRudpGetSizeReadable",
        rudp::GET_SIZE_WRITABLE => "sceRudpGetSizeWritable",
        rudp::READ => "sceRudpRead",
        rudp::WRITE => "sceRudpWrite",
        rudp::FLUSH => "sceRudpFlush",
        rudp::PROCESS_EVENTS => "sceRudpProcessEvents",
        rudp::NET_RECEIVED => "sceRudpNetReceived",
        rudp::POLL_CREATE => "sceRudpPollCreate",
        rudp::POLL_DESTROY => "sceRudpPollDestroy",
        rudp::POLL_CONTROL => "sceRudpPollControl",
        rudp::POLL_WAIT => "sceRudpPollWait",
        np_party::INIT => "sceNpPartyInit",
        np_party::TERM => "sceNpPartyTerm",
        np_party::REGISTER_HANDLER => "sceNpPartyRegisterHandler",
        np_party::CHECK_CALLBACK => "sceNpPartyCheckCallback",
        np_party::GET_STATE => "sceNpPartyGetState",
        np_party::GET_MEMBERS => "sceNpPartyGetMembers",
        np_party::GET_MEMBER_INFO => "sceNpPartyGetMemberInfo",
        np_party::GET_MEMBER_VOICE_INFO => "sceNpPartyGetMemberVoiceInfo",
        sv::COMMON_DIALOG_UNNAMED_TERMS_INIT => "SceCommonDialog_33626E2C",
        sv::COMMON_DIALOG_UNNAMED_TERMS_GET_STATUS => "SceCommonDialog_B7D4C911",
        sv::COMMON_DIALOG_UNNAMED_TERMS_GET_RESULT => "SceCommonDialog_D1858A78",
        sv::COMMON_DIALOG_UNNAMED_TERMS_TERM => "SceCommonDialog_BEBAEF25",
        sv::COMMON_DIALOG_UNNAMED_TERMS_ABORT => "SceCommonDialog_B55CF0E3",

        _ => UNKNOWN_NAME,
    }
}
