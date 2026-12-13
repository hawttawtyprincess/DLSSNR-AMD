#pragma once
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif

namespace nr::vk {

enum class BackendArch : uint32_t {
    None = 0,
    RDNA4_FP8 = 1,
    RDNA3_FP16 = 2,
};

inline const char* backend_name(BackendArch b) {
    switch (b) {
        case BackendArch::RDNA4_FP8: return "RDNA4_FP8";
        case BackendArch::RDNA3_FP16: return "RDNA3_FP16";
        default: return "None";
    }
}

struct BackendProbe {
    BackendArch arch{BackendArch::None};
    bool has_coop_ext{false};
    bool has_fp8_ext{false};
    bool has_fp8_feat{false};
    bool has_fp8_coop{false};
    bool has_fp16_coop{false};
    bool has_fp16_acc_coop{false};
};

inline std::string read_backend_override() {
    std::string env;
#ifdef _WIN32
    char buf[32] = {};
    const unsigned long n = GetEnvironmentVariableA("DLSSNR_BACKEND", buf, sizeof buf);
    if (n > 0 && n < sizeof buf) env.assign(buf, n);
#endif
    if (env.empty()) {
        if (const char* e = std::getenv("DLSSNR_BACKEND")) env = e;
    }
    for (char& c : env) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return env;
}

inline BackendProbe probe_backend(
    VkInstance instance,
    VkPhysicalDevice physical,
    PFN_vkEnumerateDeviceExtensionProperties fn_enum_ext = nullptr,
    PFN_vkGetPhysicalDeviceFeatures2 fn_get_features2 = nullptr,
    PFN_vkGetInstanceProcAddr fn_get_inst_proc = nullptr) {
    BackendProbe out;
    if (!physical) return out;
    if (!fn_enum_ext) fn_enum_ext = vkEnumerateDeviceExtensionProperties;
    if (!fn_get_features2) fn_get_features2 = vkGetPhysicalDeviceFeatures2;
    if (!fn_get_inst_proc) fn_get_inst_proc = vkGetInstanceProcAddr;

    uint32_t n = 0;
    if (fn_enum_ext(physical, nullptr, &n, nullptr) != VK_SUCCESS) return out;
    std::vector<VkExtensionProperties> have(n);
    if (fn_enum_ext(physical, nullptr, &n, have.data()) != VK_SUCCESS) return out;
    have.resize(n);
    for (const auto& e : have) {
        if (std::strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) out.has_coop_ext = true;
        if (std::strcmp(e.extensionName, VK_EXT_SHADER_FLOAT8_EXTENSION_NAME) == 0) out.has_fp8_ext = true;
    }
    if (!out.has_coop_ext) return out;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceShaderFloat8FeaturesEXT fp8{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
    VkPhysicalDeviceFeatures2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    q.pNext = &coop;
    if (out.has_fp8_ext) coop.pNext = &fp8;
    fn_get_features2(physical, &q);
    if (!coop.cooperativeMatrix) return out;
    out.has_fp8_feat = out.has_fp8_ext && fp8.shaderFloat8 && fp8.shaderFloat8CooperativeMatrix;

    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR fn_coop_props = nullptr;
    if (instance && fn_get_inst_proc) {
        fn_coop_props = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            fn_get_inst_proc(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    }
    if (fn_coop_props) {
        uint32_t mcount = 0;
        if (fn_coop_props(physical, &mcount, nullptr) == VK_SUCCESS && mcount) {
            std::vector<VkCooperativeMatrixPropertiesKHR> props(
                mcount, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
            if (fn_coop_props(physical, &mcount, props.data()) == VK_SUCCESS) {
                props.resize(mcount);
                for (const auto& m : props) {
                    if (m.MSize != 16 || m.NSize != 16 || m.KSize != 16 ||
                        m.scope != VK_SCOPE_SUBGROUP_KHR || m.saturatingAccumulation)
                        continue;
                    if (m.AType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT &&
                        m.BType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT &&
                        m.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                        m.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                        out.has_fp8_coop = true;
                    if (m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        m.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        m.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                        m.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                        out.has_fp16_coop = true;
                    if (m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        m.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        m.CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        m.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR)
                        out.has_fp16_acc_coop = true;
                }
            }
        }
    } else {
        // Instance handle was not observed yet during early device creation hook:
        // infer matrix readiness from advertised extensions + features.
        out.has_fp8_coop = out.has_fp8_feat;
        out.has_fp16_coop = true;
    }

    const std::string ov = read_backend_override();
    const bool fp8_ready = out.has_fp8_ext && out.has_fp8_feat && out.has_fp8_coop;
    const bool fp16_ready = out.has_fp16_coop;
    if (ov == "rdna3" || ov == "fp16") {
        if (fp16_ready) out.arch = BackendArch::RDNA3_FP16;
    } else if (ov == "rdna4" || ov == "fp8") {
        if (fp8_ready) out.arch = BackendArch::RDNA4_FP8;
    } else if (fp8_ready) {
        out.arch = BackendArch::RDNA4_FP8;
    } else if (fp16_ready) {
        out.arch = BackendArch::RDNA3_FP16;
    }
    return out;
}

} // namespace nr::vk
