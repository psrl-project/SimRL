// Record the outermost device submission on the worker thread, without GPU activities.
#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cupti.h>

namespace {
struct Stamp { uint64_t ns; uint64_t kind; };
thread_local std::vector<Stamp> stamps;
thread_local bool recording = false;
thread_local unsigned depth = 0;
CUpti_SubscriberHandle subscriber;
std::vector<unsigned> kinds[2];

uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
unsigned classify(const char* name) {
    if (strstr(name, "GraphLaunch")) return 1;
    if (strstr(name, "LaunchKernel") || strstr(name, "LaunchCooperativeKernel")) return 2;
    if (strstr(name, "Memcpy")) return 3;
    if (strstr(name, "Memset")) return 4;
    return 0;
}
void CUPTIAPI callback(void*, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void* data) {
    if (!recording) return;
    const auto* info = static_cast<const CUpti_CallbackData*>(data);
    if (info->callbackSite == CUPTI_API_ENTER) {
        if (depth++ == 0) stamps.push_back({now_ns(), kinds[domain == CUPTI_CB_DOMAIN_DRIVER_API][id]});
    } else {
        --depth;
    }
}
}

extern "C" int simrl_subscribe() {
    auto status = cuptiSubscribe(&subscriber, callback, nullptr);
    if (status != CUPTI_SUCCESS) return status;
    for (auto domain : {CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_CB_DOMAIN_DRIVER_API}) {
        const unsigned size = domain == CUPTI_CB_DOMAIN_DRIVER_API ?
            unsigned(CUPTI_DRIVER_TRACE_CBID_SIZE) : unsigned(CUPTI_RUNTIME_TRACE_CBID_SIZE);
        auto& ids = kinds[domain == CUPTI_CB_DOMAIN_DRIVER_API];
        ids.resize(size);
        for (unsigned id = 1; id < size; ++id) {
            const char* name = nullptr;
            if (cuptiGetCallbackName(domain, id, &name) != CUPTI_SUCCESS || !name) continue;
            ids[id] = classify(name);
            if (!ids[id]) continue;
            status = cuptiEnableCallback(1, subscriber, domain, id);
            if (status != CUPTI_SUCCESS) { cuptiUnsubscribe(subscriber); return status; }
        }
    }
    return CUPTI_SUCCESS;
}
extern "C" uint64_t simrl_begin() {
    stamps.clear();
    stamps.reserve(4096);
    depth = 0;
    recording = true;
    return now_ns();
}
extern "C" void simrl_end() { recording = false; }
extern "C" size_t simrl_rows(const Stamp** rows) {
    *rows = stamps.data();
    return stamps.size();
}
extern "C" int simrl_unsubscribe() { return cuptiUnsubscribe(subscriber); }
