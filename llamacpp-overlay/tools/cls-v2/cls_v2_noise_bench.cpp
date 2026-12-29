// SPDX-License-Identifier: MIT
// Isolated A/B benchmark (m13): AmbientNoiseCompactor (pre-Stage-1 C++17 filter)
// vs raw hostile enterprise document (~55K raw tokens, ~37% high-entropy noise,
// 25 unique structured facts, ColdSpanPool = 2048 tokens).
//
// Isolated from cls_v2_bench.cpp, cls_v2_hybrid_sim.cpp, cls_v2_vision_study.cpp,
// and cls_v2_cartridge_study.cpp.

#include "cls_v2_engine.h"
#include "cls_v2_noise_compactor.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using json = nlohmann::json;

namespace {

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::string trim(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\n' || s[a] == '\r' || s[a] == '\t')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\r' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
}

std::string strip_thought_tags(const std::string & s) {
    std::string out = s;
    for (const auto & pair : std::vector<std::pair<std::string, std::string>>{
             {"<|channel>thought", "<channel|>"},
             {"<|thought|>", "<thought|>"},
             {"<|thought>", "<thought|>"},
         }) {
        size_t a = out.find(pair.first);
        if (a != std::string::npos) {
            size_t b = out.find(pair.second, a + pair.first.size());
            if (b != std::string::npos) {
                out.erase(a, b + pair.second.size() - a);
            }
        }
    }
    return out;
}

double compute_decode_tok_s(const cls_v2::CLSQueryResult & qr) {
    const int n_gen = static_cast<int>(qr.generated_tokens.size());
    if (n_gen <= 1) return 0.0;
    const double dec_ms = qr.query_ms - qr.ttft_ms;
    if (dec_ms <= 0.05) return 0.0;
    return static_cast<double>(n_gen - 1) * 1000.0 / dec_ms;
}

double vec_mean(const std::vector<double> & v) {
    if (v.empty()) return 0.0;
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

struct FactRecord {
    int id = 0;
    std::string category;
    std::string entity;
    std::string record_line;
    std::string question;
    std::string expected;
};

std::vector<FactRecord> build_25_facts() {
    static const std::array<const char *, 25> kEntities = {
        "Aurora Gateway", "Boreal Ledger", "Cascade Broker", "Delta Vault", "Eclipse Mesh",
        "Falcon Registry", "Granite Index", "Helios Switch", "Indigo Router", "Juniper Proxy",
        "Kestrel Engine", "Lagoon Cluster", "Meridian Store", "Nimbus Cache", "Obsidian Relay",
        "Prism Scheduler", "Quartz Pipeline", "Redwood Monitor", "Solstice Bridge", "Tempest Queue",
        "Umber Collector", "Vortex Signer", "Willow Tracker", "Xenon Gateway", "Yarrow Archiver"
    };
    static const std::array<const char *, 25> kKeys = {
        "ORION-7419-KXV", "VEGA-2851-MNP", "CYGNUS-9034-QRT", "DRACO-6172-BLW", "LYRA-4508-ZFD",
        "AQUILA-8326-HJC", "SIRIUS-1749-VKP", "ALTAIR-5683-WYN", "RIGEL-3947-GTS", "SPICA-7210-CXB",
        "DENEB-6495-KMQ", "PROCYON-1832-RZL", "CAPELLA-9574-FHD", "ANTARES-4061-JNP", "ARCTURUS-8723-YVW",
        "CANOPUS-2158-TGS", "FOMALHAUT-6892-BXC", "POLLUX-3416-LKR", "CASTOR-7950-MWD", "BELLATRIX-5284-QHF",
        "MINTAKA-1637-ZPJ", "ALNILAM-9370-VNC", "ALNITAK-4821-GYT", "BETELGEUSE-8105-XRS", "SAIPH-2694-KBL"
    };
    static const std::array<const char *, 25> kMoney = {
        "482.500,00", "197.800,00", "634.250,00", "318.900,00", "756.400,00",
        "245.150,00", "891.300,00", "163.750,00", "529.600,00", "408.200,00",
        "712.850,00", "284.450,00", "945.100,00", "176.350,00", "603.700,00",
        "359.200,00", "827.650,00", "214.950,00", "568.400,00", "431.800,00",
        "793.250,00", "152.600,00", "689.150,00", "374.500,00", "918.750,00"
    };
    static const std::array<const char *, 25> kDates = {
        "2027-08-19", "2027-03-14", "2028-01-27", "2027-11-05", "2028-04-12",
        "2027-06-28", "2028-02-09", "2027-09-30", "2028-05-16", "2027-12-03",
        "2028-07-21", "2027-04-07", "2028-03-25", "2027-10-18", "2028-06-02",
        "2027-05-23", "2028-08-11", "2027-07-04", "2028-09-29", "2027-02-15",
        "2028-10-14", "2027-01-31", "2028-11-08", "2027-03-22", "2028-12-19"
    };
    static const std::array<const char *, 25> kPeople = {
        "Camila Vasconcelos", "Rafael Nogueira", "Beatriz Azevedo", "Thiago Mendonca", "Fernanda Alencar",
        "Gustavo Peixoto", "Larissa Cavalcanti", "Eduardo Barros", "Mariana Teixeira", "Lucas Monteiro",
        "Isabela Duarte", "Henrique Siqueira", "Gabriela Tavares", "Matheus Rezende", "Juliana Pacheco",
        "Bruno Albuquerque", "Amanda Freitas", "Felipe Lacerda", "Natasha Guedes", "Diego Santoro",
        "Carolina Fonseca", "Rodrigo Andrade", "Priscila Moreira", "Vitor Nascimento", "Renata Campos"
    };
    static const std::array<const char *, 7> kKeyVerbs = {
        "AUTH-KEY for", "ROTATION-TOKEN assigned to", "SIGNING-CODE registered for",
        "ACCESS-PASS reserved on", "VAULT-KEY provisioned for", "TRUST-SECRET issued to", "MASTER-PIN bound to"
    };
    static const std::array<const char *, 7> kValVerbs = {
        "CAPEX-LIMIT approved for", "BUDGET-CEILING authorized on", "ANNUAL-QUOTA granted to",
        "RESERVE-CAP locked for", "SPEND-LIMIT ratified on", "HARDWARE-BUDGET set for", "INDEMNITY-CAP assigned to"
    };
    static const std::array<const char *, 7> kDateVerbs = {
        "CUTOVER-DATE scheduled for", "MIGRATION-DEADLINE fixed on", "FREEZE-DATE declared for",
        "LAUNCH-WINDOW set on", "DECOMMISSION-DAY booked for", "RENEWAL-DATE logged on", "AUDIT-DEADLINE locked for"
    };
    static const std::array<const char *, 7> kRelVerbs = {
        "INCIDENT-LEAD designated for", "PRIMARY-OWNER named on", "ONCALL-CAPTAIN assigned to",
        "ESCALATION-CONTACT set for", "SECURITY-STEWARD bound to", "RELEASE-MANAGER chosen for", "SERVICE-CUSTODIAN named on"
    };

    std::vector<FactRecord> out;
    out.reserve(25);
    for (int i = 0; i < 25; ++i) {
        FactRecord f;
        f.id = i + 1;
        f.entity = kEntities[static_cast<size_t>(i)];
        const int cat = i % 4;
        const size_t vi = static_cast<size_t>((i / 4) % 7);
        if (cat == 0) {
            f.category = "KEY";
            f.expected = kKeys[static_cast<size_t>(i)];
            f.record_line = std::string("[RECORD ") + f.entity + "] " + kKeyVerbs[vi] + " " + f.entity
                          + " is " + f.expected + " (tier critical, scope production).\n";
            f.question = std::string("What is the authorization/key code assigned to ") + f.entity
                       + "? Respond with the exact code only.";
        } else if (cat == 1) {
            f.category = "VAL";
            f.expected = kMoney[static_cast<size_t>(i)];
            f.record_line = std::string("[LEDGER ") + f.entity + "] " + kValVerbs[vi] + " " + f.entity
                          + " equals R$ " + f.expected + " under fiscal mandate.\n";
            f.question = std::string("What is the monetary cap or budget limit (in R$) for ") + f.entity
                       + "? Respond with the exact amount only.";
        } else if (cat == 2) {
            f.category = "DATE";
            f.expected = kDates[static_cast<size_t>(i)];
            f.record_line = std::string("[SCHEDULE ") + f.entity + "] " + kDateVerbs[vi] + " " + f.entity
                          + " falls on " + f.expected + " at 03:00 UTC.\n";
            f.question = std::string("What is the scheduled date (YYYY-MM-DD) for ") + f.entity
                       + "? Respond with the exact date only.";
        } else {
            f.category = "REL";
            f.expected = kPeople[static_cast<size_t>(i)];
            f.record_line = std::string("[ROSTER ") + f.entity + "] " + kRelVerbs[vi] + " " + f.entity
                          + " reports to " + f.expected + " (badge B-" + std::to_string(3100 + i * 29) + ").\n";
            f.question = std::string("Who is the designated lead, owner, or contact person for ") + f.entity
                       + "? Respond with the full name only.";
        }
        out.push_back(std::move(f));
    }
    return out;
}

const std::vector<std::string> & get_prose_paragraphs() {
    static const std::vector<std::string> kProse = {
        "During normal daytime traffic, the regional ingress layer balances persistent HTTP connections across worker pools using weighted least-connection scheduling. Health probes inspect readiness endpoints at conservative intervals so brief garbage collection pauses do not trigger unnecessary drain cycles or cascading retries across downstream services.\n",
        "The distributed storage tier separates write-ahead journal segments from immutable snapshot objects. Background compaction merges small delta files during off-peak maintenance windows, smoothing tail latency for sequential scans while keeping write amplification bounded on consumer solid-state drives.\n",
        "Thermal telemetry gathered from dual-fan workstation enclosures shows that sustained matrix multiplications stabilize comfortably below throttling thresholds when intake filters are kept clear. Fan curves prioritize gradual acoustic ramps rather than abrupt oscillation during bursty interactive chat turns.\n",
        "Post-incident reviews consistently highlight that clear escalation trees reduce mean time to recovery far more than additional dashboard panels. Teams are encouraged to record concise timelines containing symptom onset, hypothesis tests, rollback triggers, and verification commands.\n",
        "Routing tables across hybrid local networks distinguish high-bandwidth CPU-attached PCIe lanes from chipset-attached expansion slots. Placing large output projection tensors on the direct root port prevents unnecessary device-to-host stalls whenever vocabulary-wide logits must be inspected.\n",
        "Deployment playbooks favor staged rollouts with deterministic checksum validation before switching production aliases. Configuration bundles are versioned alongside runtime flags so operators can compare latency percentiles and memory headroom across consecutive releases without ambiguity.\n",
        "Database replication pipelines stream committed row mutations to analytical read replicas over encrypted sockets. Lag monitors track both byte backlog and replay transaction age, alerting operators only when replication drift persists beyond the configured grace period.\n",
        "Observability agents aggregate structured counters in fixed memory ring buffers before flushing compressed batches over local loopback interfaces. Dropping redundant heartbeat lines keeps storage retention predictable across extended multi-week benchmark campaigns.\n",
        "Security auditing guidelines verify that temporary credentials expire automatically after scheduled maintenance exercises. Static configuration files remain free of private paths or raw tokens, while checksum logs document reproducible artifact provenance.\n",
        "Memory allocators in modern inference engines reserve unified paged buffers up front so interactive decoding never triggers mid-sentence reallocation jitter. Keeping working sets well inside physical VRAM prevents silent paging to host RAM over slow peripheral links.\n",
        "In multi-turn conversational systems, recent dialogue turns carry subtle pragmatic cues such as pronouns, tone shifts, and implicit constraints. Preserving a contiguous literal hot tail ensures natural continuity while older background archives reside in compact episodic storage.\n",
        "Sliding window attention layers operate efficiently on fixed local neighborhoods, whereas periodic global layers link distant facts across the full active sequence. Re-materializing compacted prefixes cleanly preserves positional consistency across both attention families.\n",
        "Asynchronous batch schedulers separate interactive user prompts from background indexing jobs. Yielding compute slices between long document chunks keeps first-token latency responsive even when ingesting archival reports.\n",
        "File system caching policies prefer sequential read-ahead hints when streaming multi-gigabyte model weights from disk. Memory-mapped loading reduces cold-start RSS spikes while letting the operating system evict unused metadata pages under pressure.\n",
        "Operational readiness drills verify backup restoration speeds periodically rather than trusting static archival logs. Measuring both snapshot serialization size and deserialization bandwidth reveals whether disk offloading or RAM swapping better suits interactive budgets.\n",
        "Load-shedding thresholds protect shared inference workers from sudden bursts of oversized attachments. Redirecting bulky documents through a dedicated summarization path prevents transient inputs from evicting active conversation context.\n"
    };
    return kProse;
}

std::string rand_b64(std::mt19937_64 & rng, size_t len) {
    static constexpr char kA[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string s;
    s.reserve(len);
    for (size_t i = 0; i < len; ++i) s.push_back(kA[rng() % 64]);
    return s;
}

std::string rand_hex(std::mt19937_64 & rng, size_t len) {
    static constexpr char kH[] = "0123456789abcdef";
    std::string s;
    s.reserve(len);
    for (size_t i = 0; i < len; ++i) s.push_back(kH[rng() % 16]);
    return s;
}

std::string make_noise_block(std::mt19937_64 & rng, int idx, cls_v2::NoiseKind & out_kind) {
    const int mod = idx % 4;
    if (mod == 0) {
        out_kind = cls_v2::NoiseKind::Base64;
        if (idx % 8 == 0) {
            // PEM certificate block
            std::string s = "-----BEGIN CERTIFICATE-----\n";
            for (int r = 0; r < 14; ++r) s += rand_b64(rng, 64) + "\n";
            s += "-----END CERTIFICATE-----\n";
            return s;
        }
        // Inline data URI + raw base64 blob
        return "embedded_asset=data:image/png;base64," + rand_b64(rng, 760) + "==" + "\n";
    }
    if (mod == 1) {
        out_kind = cls_v2::NoiseKind::HexDump;
        if (idx % 8 == 1) {
            std::string s;
            for (int r = 0; r < 14; ++r) {
                char pfx[16];
                std::snprintf(pfx, sizeof(pfx), "%08x: ", (idx * 256 + r * 16));
                s += pfx;
                for (int b = 0; b < 16; ++b) {
                    s += rand_hex(rng, 2);
                    if (b + 1 < 16) s += ' ';
                }
                s += "\n";
            }
            return s;
        }
        return "packet_digest_blob=" + rand_hex(rng, 640) + "\n";
    }
    if (mod == 2) {
        out_kind = cls_v2::NoiseKind::MinifiedJson;
        if (idx % 8 == 2) {
            std::string s = "{\"bundle\":\"telemetry-v" + std::to_string(idx) + "\",\"nodes\":[";
            for (int k = 0; k < 28; ++k) {
                if (k > 0) s += ',';
                s += "{\"id\":\"" + rand_hex(rng, 8) + "\",\"h\":\"" + rand_hex(rng, 16) + "\",\"m\":" + std::to_string((rng() % 900) + 100) + "}";
            }
            s += "]}\n";
            return s;
        }
        std::string s = "const _b" + std::to_string(idx) + "=(function(e,t){var r={";
        for (int k = 0; k < 24; ++k) {
            if (k > 0) s += ',';
            s += "k" + std::to_string(k) + ":\"" + rand_hex(rng, 18) + "\"";
        }
        s += "};return Object.keys(r).map(function(x){return r[x]+e+t});});\n";
        return s;
    }
    out_kind = cls_v2::NoiseKind::Lockfile;
    if (idx % 8 == 3) {
        std::string s;
        for (int k = 0; k < 4; ++k) {
            s += "[[package]]\n";
            s += "name = \"dep-" + std::to_string(idx) + "-" + std::to_string(k) + "\"\n";
            s += "version = \"1." + std::to_string(k + 1) + ".0\"\n";
            s += "source = \"registry+https://github.com/rust-lang/crates.io-index\"\n";
            s += "checksum = \"" + rand_hex(rng, 64) + "\"\n\n";
        }
        return s;
    }
    std::string s = "    \"node_modules/pkg-" + std::to_string(idx) + "\": {\n";
    for (int k = 0; k < 3; ++k) {
        s += "      \"version\": \"2." + std::to_string(k) + ".4\",\n";
        s += "      \"resolved\": \"https://registry.npmjs.org/pkg-" + std::to_string(idx) + "/-/pkg-" + std::to_string(k) + ".tgz\",\n";
        s += "      \"integrity\": \"sha512-" + rand_b64(rng, 86) + "==\",\n";
        s += "      \"license\": \"MIT\"\n";
    }
    s += "    },\n";
    return s;
}

struct ByteRange {
    size_t start = 0;
    size_t end = 0;
    cls_v2::NoiseKind kind = cls_v2::NoiseKind::Base64;
};

struct HostileDoc {
    std::string text;
    std::vector<FactRecord> facts;
    std::vector<ByteRange> noise_ranges;
    std::vector<int32_t> tokens;
    std::vector<size_t> c0;
    std::vector<size_t> c1;
    int raw_noise_tokens = 0;
    double raw_noise_ratio = 0.0;
    int fact_max_skel_freq = 0;
};

bool overlaps_any(size_t a, size_t b, const std::vector<ByteRange> & ranges) {
    for (const auto & r : ranges) {
        if (a < r.end && b > r.start) return true;
    }
    return false;
}

int check_fact_max_skel_freq(const std::string & doc_text, const std::vector<FactRecord> & facts, int min_skel_len) {
    auto tbl = cls_v2::build_line_skeleton_table(doc_text, min_skel_len);
    std::unordered_map<std::string, int> skel_freq;
    for (size_t i = 0; i < tbl.skels.size(); ++i) {
        if (static_cast<int>(tbl.skels[i].size()) >= min_skel_len) {
            skel_freq[tbl.skels[i]] = tbl.line_freqs[i];
        }
    }
    int max_f = 1;
    for (const auto & f : facts) {
        std::string sk = cls_v2::normalize_line_skeleton(f.record_line);
        auto it = skel_freq.find(sk);
        if (it != skel_freq.end() && it->second > max_f) {
            max_f = it->second;
        }
    }
    return max_f;
}

HostileDoc build_hostile_doc(const cls_v2::CLSV2Engine & engine, int min_skel_len, int n_noise_blocks = 36) {
    std::mt19937_64 rng(20261228ULL);
    HostileDoc doc;
    doc.facts = build_25_facts();

    std::string text = "<bos><|turn>user\n[HOSTILE ENTERPRISE LOG & ARTIFACT DUMP]\n";
    const auto & prose = get_prose_paragraphs();

    // Target ~34K prose/telemetry tokens + ~21.4K noise tokens (~55.4K total, ~38.6% noise).
    const int total_slots = 25;
    int noise_idx = 0;
    int prose_idx = 0;
    const int prose_per_slot = 22;

    for (int f = 0; f < total_slots; ++f) {
        for (int p = 0; p < prose_per_slot; ++p) {
            text += prose[static_cast<size_t>(prose_idx) % prose.size()];
            if (p % 3 == 0) {
                const int seq = f * 20 + p + 100;
                text += "Operational telemetry note #" + std::to_string(seq)
                      + ": shard " + std::to_string((seq % 8) + 1)
                      + " nominal, queue drained, retries=0, latency=11."
                      + std::to_string(seq % 9) + "ms.\n";
            }
            ++prose_idx;
        }
        // Inject fact line separated by clean prose
        text += doc.facts[static_cast<size_t>(f)].record_line;
        text += prose[static_cast<size_t>(prose_idx++) % prose.size()];

        // Inject 1 or 2 noise blocks right after/between prose (total = n_noise_blocks)
        const int inject_here = (noise_idx < n_noise_blocks) ? ((f < (n_noise_blocks - total_slots)) ? 2 : 1) : 0;
        for (int nb = 0; nb < inject_here && noise_idx < n_noise_blocks; ++nb) {
            cls_v2::NoiseKind nk;
            std::string blob = make_noise_block(rng, noise_idx++, nk);
            const size_t bs = text.size();
            text += blob;
            doc.noise_ranges.push_back({bs, text.size(), nk});
        }
    }
    // Trailing prose so facts aren't sitting at the very end
    for (int p = 0; p < 16; ++p) {
        text += prose[static_cast<size_t>(prose_idx++) % prose.size()];
    }

    doc.text = std::move(text);
    doc.tokens = engine.tokenize_with_offsets(doc.text, false, true, doc.c0, doc.c1);
    doc.raw_noise_tokens = 0;
    for (size_t i = 0; i < doc.tokens.size(); ++i) {
        if (overlaps_any(doc.c0[i], doc.c1[i], doc.noise_ranges)) {
            ++doc.raw_noise_tokens;
        }
    }
    doc.raw_noise_ratio = doc.tokens.empty() ? 0.0
        : (static_cast<double>(doc.raw_noise_tokens) / static_cast<double>(doc.tokens.size()));
    doc.fact_max_skel_freq = check_fact_max_skel_freq(doc.text, doc.facts, min_skel_len);
    return doc;
}

struct ArmResult {
    std::string name;
    int tokens = 0;
    double stage1_ms = 0.0;
    double stage1_tok_per_s = 0.0;
    double reduce_cpu_ms = 0.0;
    int num_chunks = 0;
    int num_micro_batches = 0;
    int cpu_fallback_ubatches = 0;
    double stage1_noise_shed_ratio = 0.0;
    bool is_calibrated = true;
    int stock_m9_1536_retained = 0;
    int candidates = 0;
    int cartridge_tokens = 0;
    int retained_spans = 0;
    int noise_wasted_spans = 0;
    int noise_wasted_tokens = 0;
    double materialize_ms = 0.0;
    int facts_in_pool = 0;
    int facts_recalled = 0;
    double mean_ttft_ms = 0.0;
    double mean_decode_tok_per_s = 0.0;
    json by_category;
    json missed;
};

std::vector<float> local_sliding_sum(const std::vector<float> & x, int win) {
    const int n = static_cast<int>(x.size());
    std::vector<float> out(static_cast<size_t>(n), 0.0f);
    if (n == 0 || win <= 0) return out;
    std::vector<double> ps(static_cast<size_t>(n + 1), 0.0);
    for (int i = 0; i < n; ++i) ps[static_cast<size_t>(i + 1)] = ps[static_cast<size_t>(i)] + static_cast<double>(x[static_cast<size_t>(i)]);
    const int half = win / 2;
    for (int i = 0; i < n; ++i) {
        const int lo = std::max(0, i - half);
        const int hi = std::min(n, lo + win);
        out[static_cast<size_t>(i)] = static_cast<float>(ps[static_cast<size_t>(hi)] - ps[static_cast<size_t>(lo)]);
    }
    return out;
}

ArmResult eval_arm_from_raw(
    cls_v2::CLSV2Engine & engine,
    const std::string & name,
    const cls_v2::CLSRawSalienceResult & raw_sal,
    const std::string & text,
    const std::vector<int32_t> & tokens,
    const std::vector<size_t> & c0,
    const std::vector<size_t> & c1,
    const std::vector<FactRecord> & facts,
    const std::vector<int32_t> & stops,
    const cls_v2::SalienceConfig & arm_cfg,
    const cls_v2::SalienceConfig & stock_cfg,
    const std::vector<ByteRange> * raw_noise_ranges,
    bool is_treatment,
    bool apply_marker_mask,
    int pool_budget = 2048,
    int max_spans = 64) {
    ArmResult res;
    res.name = name;
    res.tokens = static_cast<int>(tokens.size());
    res.stage1_ms = raw_sal.stage1_ms;
    res.stage1_tok_per_s = (res.stage1_ms > 0.0) ? (static_cast<double>(tokens.size()) * 1000.0 / res.stage1_ms) : 0.0;
    res.reduce_cpu_ms = raw_sal.reduce_cpu_ms;
    res.num_chunks = raw_sal.num_chunks;
    res.num_micro_batches = raw_sal.num_micro_batches;
    res.cpu_fallback_ubatches = raw_sal.cpu_fallback_ubatches;

    auto sig = cls_v2::build_salience_signals(raw_sal.raw, tokens, text, engine.vocab_size(), arm_cfg);
    if (apply_marker_mask) {
        auto mmask = cls_v2::build_noise_marker_token_mask(text, static_cast<int>(tokens.size()), &c0, &c1);
        for (size_t i = 0; i < mmask.size(); ++i) {
            if (mmask[i]) {
                sig.is_noise[i] = 1u;
                sig.excess_spike_bits[i] = 0.0f;
                sig.fork_score[i] = 0.0f;
                sig.violation_ratio[i] = 0.0f;
            }
        }
        sig.macro_excess_bits = local_sliding_sum(sig.excess_spike_bits, arm_cfg.macro_window);
        sig.micro_excess_bits = local_sliding_sum(sig.excess_spike_bits, arm_cfg.micro_window);
        size_t nc = 0;
        for (uint8_t v : sig.is_noise) nc += v;
        sig.noise_shed_ratio = tokens.empty() ? 0.0f : static_cast<float>(nc) / static_cast<float>(tokens.size());
    }
    res.stage1_noise_shed_ratio = sig.noise_shed_ratio;
    res.is_calibrated = sig.is_calibrated;

    auto ends_line = cls_v2::build_token_ends_line(text, static_cast<int>(tokens.size()), &c0, &c1);
    auto is_bp = cls_v2::build_token_is_boilerplate_line(text, static_cast<int>(tokens.size()), &c0, &c1, arm_cfg.min_skel_len, 3);

    // Stock m9 (1536 tok, 24 spans) CPU diagnostic
    {
        auto sc = cls_v2::extract_intrinsic_candidates(
            sig, tokens, stock_cfg,
            ends_line.empty() ? nullptr : &ends_line,
            is_bp.empty() ? nullptr : &is_bp,
            text.empty() ? nullptr : &text, &c0, &c1);
        sc = cls_v2::demote_template_boilerplate(std::move(sc), text, tokens, &c0, &c1, stock_cfg.min_skel_len, stock_cfg.max_candidates);
        auto sp = cls_v2::select_and_pack_hippocampus(tokens, sc, sig.is_noise, sig.noise_shed_ratio, stock_cfg, 128);
        const std::string low_sp = to_lower(engine.detokenize(sp.tokens));
        for (const auto & f : facts) {
            if (low_sp.find(to_lower(f.expected)) != std::string::npos) res.stock_m9_1536_retained++;
        }
    }

    auto cands = cls_v2::extract_intrinsic_candidates(
        sig, tokens, arm_cfg,
        ends_line.empty() ? nullptr : &ends_line,
        is_bp.empty() ? nullptr : &is_bp,
        text.empty() ? nullptr : &text, &c0, &c1);
    cands = cls_v2::demote_template_boilerplate(std::move(cands), text, tokens, &c0, &c1, arm_cfg.min_skel_len, arm_cfg.max_candidates);
    res.candidates = static_cast<int>(cands.size());

    // Pack 2048-token ColdSpanPool
    std::vector<size_t> t0, t1;
    auto prefix_toks = engine.tokenize_with_offsets("<bos><|turn>user\n[CLS-V2 CARTRIDGE ARCHIVE]\n", false, true, t0, t1);
    auto nl_toks = engine.tokenize_with_offsets("\n", false, true, t0, t1);
    const int32_t sep_tok = nl_toks.empty() ? 0 : nl_toks[0];
    const int32_t bos = static_cast<int32_t>(engine.bos_token());

    const int L = static_cast<int>(tokens.size());
    int remaining = std::max(0, pool_budget - static_cast<int>(prefix_toks.size()));
    std::vector<uint8_t> used(static_cast<size_t>(L), 0u);
    if (apply_marker_mask) {
        for (int i = 0; i < L; ++i) {
            if (sig.is_noise[static_cast<size_t>(i)]) used[static_cast<size_t>(i)] = 1u;
        }
    }
    std::vector<std::pair<int, int>> selected;
    for (const auto & cand : cands) {
        if (static_cast<int>(selected.size()) >= max_spans) break;
        int a = std::max(0, std::min(L, cand.start_tok));
        int b = std::max(a, std::min(L, cand.end_tok));
        while (a < b && (tokens[static_cast<size_t>(a)] == bos || used[static_cast<size_t>(a)])) ++a;
        while (b > a && (tokens[static_cast<size_t>(b - 1)] == bos || used[static_cast<size_t>(b - 1)])) --b;
        const int span_len = b - a;
        if (span_len < (cand.is_critical ? 1 : 3)) continue;
        int ovl = 0;
        for (int i = a; i < b; ++i) ovl += used[static_cast<size_t>(i)];
        if (static_cast<float>(ovl) / static_cast<float>(span_len) >= (cand.is_critical ? 0.99f : 0.70f)) continue;
        const int need = span_len + (selected.empty() ? 0 : 1);
        if (need <= remaining) {
            selected.emplace_back(a, b);
            for (int i = a; i < b; ++i) used[static_cast<size_t>(i)] = 1u;
            remaining -= need;
        }
    }
    std::sort(selected.begin(), selected.end());
    res.retained_spans = static_cast<int>(selected.size());

    // Measure noise wasted slots & tokens in ColdSpanPool
    for (auto [a, b] : selected) {
        bool is_noise_span = false;
        int noise_tok_in_span = 0;
        if (!is_treatment && raw_noise_ranges != nullptr) {
            for (int i = a; i < b; ++i) {
                if (overlaps_any(c0[static_cast<size_t>(i)], c1[static_cast<size_t>(i)], *raw_noise_ranges)) {
                    is_noise_span = true;
                    ++noise_tok_in_span;
                }
            }
        } else if (is_treatment) {
            const size_t ba = c0[static_cast<size_t>(a)];
            const size_t bb = std::min(text.size(), c1[static_cast<size_t>(b - 1)]);
            if (bb > ba) {
                const std::string slice = text.substr(ba, bb - ba);
                if (slice.find("[noise_shed:") != std::string::npos) {
                    is_noise_span = true;
                    noise_tok_in_span = (b - a);
                }
            }
        }
        if (is_noise_span) {
            res.noise_wasted_spans++;
            res.noise_wasted_tokens += noise_tok_in_span;
        }
    }

    std::vector<int32_t> cart_toks = prefix_toks;
    for (size_t s = 0; s < selected.size(); ++s) {
        if (s > 0) cart_toks.push_back(sep_tok);
        auto [a, b] = selected[s];
        for (int i = a; i < b; ++i) {
            if (tokens[static_cast<size_t>(i)] != bos) cart_toks.push_back(tokens[static_cast<size_t>(i)]);
        }
    }
    if (static_cast<int>(cart_toks.size()) > pool_budget) cart_toks.resize(static_cast<size_t>(pool_budget));
    res.cartridge_tokens = static_cast<int>(cart_toks.size());

    const std::string low_cart = to_lower(engine.detokenize(cart_toks));
    std::unordered_set<int> in_pool_set;
    for (size_t fi = 0; fi < facts.size(); ++fi) {
        if (low_cart.find(to_lower(facts[fi].expected)) != std::string::npos) {
            res.facts_in_pool++;
            in_pool_set.insert(static_cast<int>(fi));
        }
    }

    res.materialize_ms = engine.reset_session_kv(cart_toks);

    std::vector<double> ttfts, dec_tps;
    std::unordered_map<std::string, int> cat_total, cat_in_pool, cat_recalled;
    res.missed = json::array();
    for (size_t fi = 0; fi < facts.size(); ++fi) {
        const auto & f = facts[fi];
        cat_total[f.category]++;
        const bool in_pool = (in_pool_set.count(static_cast<int>(fi)) > 0);
        if (in_pool) cat_in_pool[f.category]++;

        const std::string q_str = "\n\n" + f.question + "<turn|>\n<|turn>model\n";
        std::vector<size_t> qc0, qc1;
        auto q_toks = engine.tokenize_with_offsets(q_str, false, true, qc0, qc1);
        auto qr = engine.query(q_toks, 32, stops);
        const std::string cleaned = trim(strip_thought_tags(qr.raw_output));

        ttfts.push_back(qr.ttft_ms);
        const double dtps = compute_decode_tok_s(qr);
        if (dtps > 0.0) dec_tps.push_back(dtps);

        const bool hit = (to_lower(cleaned).find(to_lower(f.expected)) != std::string::npos);
        if (hit) {
            res.facts_recalled++;
            cat_recalled[f.category]++;
        } else {
            res.missed.push_back({
                {"id", f.id},
                {"category", f.category},
                {"entity", f.entity},
                {"in_pool", in_pool},
                {"expected", f.expected},
                {"got", cleaned.substr(0, 80)}
            });
        }
    }
    res.mean_ttft_ms = vec_mean(ttfts);
    res.mean_decode_tok_per_s = vec_mean(dec_tps);
    res.by_category = json::object();
    for (const char * cn : {"KEY", "VAL", "DATE", "REL"}) {
        res.by_category[cn] = {
            {"total", cat_total[cn]},
            {"in_pool", cat_in_pool[cn]},
            {"recalled", cat_recalled[cn]}
        };
    }
    return res;
}

json arm_to_json(const ArmResult & a) {
    return {
        {"name", a.name},
        {"tokens", a.tokens},
        {"stage1_ms", a.stage1_ms},
        {"stage1_tok_per_s", a.stage1_tok_per_s},
        {"reduce_cpu_ms", a.reduce_cpu_ms},
        {"num_chunks", a.num_chunks},
        {"num_micro_batches", a.num_micro_batches},
        {"cpu_fallback_ubatches", a.cpu_fallback_ubatches},
        {"stage1_noise_shed_ratio", a.stage1_noise_shed_ratio},
        {"is_calibrated", a.is_calibrated},
        {"stock_m9_1536_retained", a.stock_m9_1536_retained},
        {"candidates", a.candidates},
        {"cartridge_tokens", a.cartridge_tokens},
        {"retained_spans", a.retained_spans},
        {"noise_wasted_spans", a.noise_wasted_spans},
        {"noise_wasted_tokens", a.noise_wasted_tokens},
        {"materialize_ms", a.materialize_ms},
        {"facts_in_pool", a.facts_in_pool},
        {"facts_recalled", a.facts_recalled},
        {"pool_retention_rate", static_cast<double>(a.facts_in_pool) / 25.0},
        {"llm_recall_rate", static_cast<double>(a.facts_recalled) / 25.0},
        {"mean_ttft_ms", a.mean_ttft_ms},
        {"mean_decode_tok_per_s", a.mean_decode_tok_per_s},
        {"by_category", a.by_category},
        {"missed", a.missed}
    };
}

} // namespace

int main(int argc, char ** argv) {
    cls_v2::CLSV2EngineConfig cfg;
    cfg.n_ctx = 8192;
    cfg.micro_batch = 512;
    cfg.chunk_size = 1024;
    cfg.n_threads = 8;
    cfg.gpu_reduce = true;
    int n_noise_blocks = 36;
    std::string output_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--model") cfg.model_path = next();
        else if (arg == "--device") cfg.devices_csv = next();
        else if (arg == "--tensor-split") cfg.tensor_split_csv = next();
        else if (arg == "--main-gpu") cfg.main_gpu = std::stoi(next());
        else if (arg == "--kv-q4") cfg.kv_q4_0 = true;
        else if (arg == "--fa") {
            std::string v = next();
            if (v == "on") cfg.flash_attn = 1;
            else if (v == "off") cfg.flash_attn = 0;
            else cfg.flash_attn = -1;
        } else if (arg == "--micro-batch") cfg.micro_batch = std::stoi(next());
        else if (arg == "--chunk-size") cfg.chunk_size = std::stoi(next());
        else if (arg == "--ctx") cfg.n_ctx = static_cast<uint32_t>(std::stoul(next()));
        else if (arg == "--threads") cfg.n_threads = std::stoi(next());
        else if (arg == "--noise-blocks") n_noise_blocks = std::stoi(next());
        else if (arg == "--output") output_path = next();
        else if (arg == "--help" || arg == "-h") {
            std::printf("Usage: llama-cls-v2-noise-bench --model PATH [--device ...] [--tensor-split ...] [--main-gpu N] [--kv-q4] [--fa on|off|auto] [--micro-batch 512] [--ctx 8192] [--noise-blocks 40] [--output JSON]\n");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown arg: %s\n", arg.c_str());
            return 2;
        }
    }
    if (cfg.model_path.empty()) {
        std::fprintf(stderr, "Error: --model is required\n");
        return 2;
    }

    try {
        cls_v2::CLSV2Engine engine(cfg);
        const auto stops = engine.default_stop_tokens();

        cls_v2::SalienceConfig stock_cfg = cfg.salience;
        cls_v2::SalienceConfig arm_cfg = cfg.salience;
        arm_cfg.max_macro_peaks = 64;
        arm_cfg.max_micro_peaks = 64;
        arm_cfg.max_fork_peaks = 32;
        arm_cfg.max_violation_peaks = 32;
        arm_cfg.max_candidates = 128;

        auto doc = build_hostile_doc(engine, arm_cfg.min_skel_len, n_noise_blocks);
        std::printf("\n=== Hostile Document Generated ===\n");
        std::printf("  raw_bytes=%zu raw_tokens=%zu raw_noise_tokens=%d (%.1f%%) noise_blocks=%zu fact_max_skel_freq=%d\n",
                    doc.text.size(), doc.tokens.size(), doc.raw_noise_tokens,
                    doc.raw_noise_ratio * 100.0, doc.noise_ranges.size(), doc.fact_max_skel_freq);
        if (doc.fact_max_skel_freq > 1) {
            throw std::runtime_error("Fact skeleton collision detected!");
        }

        // Run AmbientNoiseCompactor BEFORE Stage 1
        auto comp = cls_v2::compact_ambient_noise(doc.text);
        std::vector<size_t> cc0, cc1;
        auto comp_tokens = engine.tokenize_with_offsets(comp.text, false, true, cc0, cc1);
        const double token_reduction_pct = doc.tokens.empty() ? 0.0
            : (100.0 * static_cast<double>(doc.tokens.size() - comp_tokens.size()) / static_cast<double>(doc.tokens.size()));
        const double byte_reduction_pct = doc.text.empty() ? 0.0
            : (100.0 * static_cast<double>(doc.text.size() - comp.text.size()) / static_cast<double>(doc.text.size()));

        int facts_survived_compactor = 0;
        for (const auto & f : doc.facts) {
            if (comp.text.find(f.record_line) != std::string::npos) {
                facts_survived_compactor++;
            }
        }
        const int false_positives_on_facts = static_cast<int>(doc.facts.size()) - facts_survived_compactor;

        std::printf("=== AmbientNoiseCompactor Pre-Filter ===\n");
        std::printf("  elapsed=%.2f ms | bytes: %zu -> %zu (-%.1f%%) | tokens: %zu -> %zu (-%.1f%%)\n",
                    comp.stats.elapsed_ms, doc.text.size(), comp.text.size(), byte_reduction_pct,
                    doc.tokens.size(), comp_tokens.size(), token_reduction_pct);
        std::printf("  blocks: total=%d (base64=%d hex_dump=%d minified_json=%d lockfile=%d) | facts_intact=%d/25 (fp=%d)\n",
                    comp.stats.blocks_total,
                    comp.stats.blocks_by_type[0], comp.stats.blocks_by_type[1],
                    comp.stats.blocks_by_type[2], comp.stats.blocks_by_type[3],
                    facts_survived_compactor, false_positives_on_facts);

        // Control: WITHOUT AmbientNoiseCompactor
        std::printf("\n=== ARM A: Control (SEM AmbientNoiseCompactor) ===\n");
        auto raw_ctrl = engine.compute_raw_salience(doc.tokens, /*clear_all_memory=*/true);
        auto ctrl = eval_arm_from_raw(engine, "control_no_compactor", raw_ctrl,
                                      doc.text, doc.tokens, doc.c0, doc.c1,
                                      doc.facts, stops, arm_cfg, stock_cfg,
                                      &doc.noise_ranges, /*is_treatment=*/false, /*apply_marker_mask=*/false);
        std::printf("  stage1=%.1f ms (%.1f tok/s, fb=%d) | pool=%d/25 | recall=%d/25 | noise_wasted=%d spans (%d tok) | stock_m9=%d/25 | mat=%.1f ms ttft=%.1f ms dec=%.1f tok/s\n",
                    ctrl.stage1_ms, ctrl.stage1_tok_per_s, ctrl.cpu_fallback_ubatches,
                    ctrl.facts_in_pool, ctrl.facts_recalled,
                    ctrl.noise_wasted_spans, ctrl.noise_wasted_tokens,
                    ctrl.stock_m9_1536_retained, ctrl.materialize_ms, ctrl.mean_ttft_ms, ctrl.mean_decode_tok_per_s);

        // Single Treatment Stage 1 GPU pass shared between naive (no marker mask) and marker-masked Treatment
        auto raw_treat = engine.compute_raw_salience(comp_tokens, /*clear_all_memory=*/true);

        std::printf("\n=== ARM B0: Treatment Naive (SEM marker mask — SHA-256 surprisal trap) ===\n");
        auto treat_naive = eval_arm_from_raw(engine, "treatment_naive_no_marker_mask", raw_treat,
                                             comp.text, comp_tokens, cc0, cc1,
                                             doc.facts, stops, arm_cfg, stock_cfg,
                                             nullptr, /*is_treatment=*/true, /*apply_marker_mask=*/false);
        std::printf("  stage1=%.1f ms (%.1f tok/s, fb=%d) | pool=%d/25 | recall=%d/25 | noise_wasted=%d spans (%d tok) | stock_m9=%d/25 | mat=%.1f ms ttft=%.1f ms dec=%.1f tok/s\n",
                    treat_naive.stage1_ms, treat_naive.stage1_tok_per_s, treat_naive.cpu_fallback_ubatches,
                    treat_naive.facts_in_pool, treat_naive.facts_recalled,
                    treat_naive.noise_wasted_spans, treat_naive.noise_wasted_tokens,
                    treat_naive.stock_m9_1536_retained, treat_naive.materialize_ms, treat_naive.mean_ttft_ms, treat_naive.mean_decode_tok_per_s);

        std::printf("\n=== ARM B: Treatment (COM AmbientNoiseCompactor + marker mask) ===\n");
        auto treat = eval_arm_from_raw(engine, "treatment_with_compactor", raw_treat,
                                       comp.text, comp_tokens, cc0, cc1,
                                       doc.facts, stops, arm_cfg, stock_cfg,
                                       nullptr, /*is_treatment=*/true, /*apply_marker_mask=*/true);
        std::printf("  stage1=%.1f ms (%.1f tok/s, fb=%d) | pool=%d/25 | recall=%d/25 | noise_wasted=%d spans (%d tok) | stock_m9=%d/25 | mat=%.1f ms ttft=%.1f ms dec=%.1f tok/s\n",
                    treat.stage1_ms, treat.stage1_tok_per_s, treat.cpu_fallback_ubatches,
                    treat.facts_in_pool, treat.facts_recalled,
                    treat.noise_wasted_spans, treat.noise_wasted_tokens,
                    treat.stock_m9_1536_retained, treat.materialize_ms, treat.mean_ttft_ms, treat.mean_decode_tok_per_s);

        const double stage1_speedup = (treat.stage1_ms > 0.0) ? (ctrl.stage1_ms / treat.stage1_ms) : 0.0;
        const double total_ingest_speedup = (comp.stats.elapsed_ms + treat.stage1_ms > 0.0)
            ? (ctrl.stage1_ms / (comp.stats.elapsed_ms + treat.stage1_ms)) : 0.0;

        std::printf("\n=== A/B Summary ===\n");
        std::printf("  token_reduction=%.1f%% | compactor_ms=%.2f ms | stage1_speedup=%.2fx | total_ingest_speedup=%.2fx\n",
                    token_reduction_pct, comp.stats.elapsed_ms, stage1_speedup, total_ingest_speedup);
        std::printf("  noise_wasted_spans: %d -> %d (naive %d) | noise_wasted_tokens: %d -> %d (naive %d)\n",
                    ctrl.noise_wasted_spans, treat.noise_wasted_spans, treat_naive.noise_wasted_spans,
                    ctrl.noise_wasted_tokens, treat.noise_wasted_tokens, treat_naive.noise_wasted_tokens);
        std::printf("  facts_in_pool: %d/25 -> %d/25 (naive %d/25) | facts_recalled: %d/25 -> %d/25 (naive %d/25)\n",
                    ctrl.facts_in_pool, treat.facts_in_pool, treat_naive.facts_in_pool,
                    ctrl.facts_recalled, treat.facts_recalled, treat_naive.facts_recalled);

        json receipt = {
            {"experiment", "m13_ambient_noise_compactor"},
            {"backend", "llama.cpp-vulkan-radv-gfx1200"},
            {"llama_cpp_base_commit", "244df00"},
            {"model_file", "gemma-4-26B-A4B-it-Q4_0.gguf"},
            {"devices", engine.loaded_devices()},
            {"tensor_split", cfg.tensor_split_csv},
            {"main_gpu", cfg.main_gpu},
            {"n_ctx", cfg.n_ctx},
            {"micro_batch", cfg.micro_batch},
            {"kv_cache_type", cfg.kv_q4_0 ? "q4_0" : "f16"},
            {"flash_attn", (cfg.flash_attn == 1) ? "on" : ((cfg.flash_attn == 0) ? "off" : "auto")},
            {"pool_budget", 2048},
            {"max_spans", 64},
            {"hostile_document", {
                {"raw_bytes", doc.text.size()},
                {"raw_tokens", static_cast<int>(doc.tokens.size())},
                {"raw_noise_tokens", doc.raw_noise_tokens},
                {"raw_noise_ratio", doc.raw_noise_ratio},
                {"raw_noise_pct", doc.raw_noise_ratio * 100.0},
                {"injected_noise_blocks", static_cast<int>(doc.noise_ranges.size())},
                {"n_facts", 25},
                {"fact_max_skel_freq", doc.fact_max_skel_freq}
            }},
            {"compactor", {
                {"elapsed_ms", comp.stats.elapsed_ms},
                {"input_bytes", comp.stats.input_bytes},
                {"output_bytes", comp.stats.output_bytes},
                {"byte_reduction_pct", byte_reduction_pct},
                {"tokens_before", static_cast<int>(doc.tokens.size())},
                {"tokens_after", static_cast<int>(comp_tokens.size())},
                {"token_reduction_pct", token_reduction_pct},
                {"blocks_total", comp.stats.blocks_total},
                {"blocks_by_type", {
                    {"base64", comp.stats.blocks_by_type[0]},
                    {"hex_dump", comp.stats.blocks_by_type[1]},
                    {"minified_json", comp.stats.blocks_by_type[2]},
                    {"lockfile", comp.stats.blocks_by_type[3]}
                }},
                {"bytes_shed_by_type", {
                    {"base64", comp.stats.bytes_shed_by_type[0]},
                    {"hex_dump", comp.stats.bytes_shed_by_type[1]},
                    {"minified_json", comp.stats.bytes_shed_by_type[2]},
                    {"lockfile", comp.stats.bytes_shed_by_type[3]}
                }},
                {"facts_survived_verbatim", facts_survived_compactor},
                {"false_positives_on_facts", false_positives_on_facts}
            }},
            {"control_no_compactor", arm_to_json(ctrl)},
            {"treatment_naive_no_marker_mask", arm_to_json(treat_naive)},
            {"treatment_with_compactor", arm_to_json(treat)},
            {"comparison", {
                {"stage1_speedup", stage1_speedup},
                {"total_ingest_speedup", total_ingest_speedup},
                {"stage1_time_saved_ms", ctrl.stage1_ms - treat.stage1_ms},
                {"total_time_saved_ms", ctrl.stage1_ms - (comp.stats.elapsed_ms + treat.stage1_ms)},
                {"noise_wasted_spans_delta", treat.noise_wasted_spans - ctrl.noise_wasted_spans},
                {"noise_wasted_tokens_delta", treat.noise_wasted_tokens - ctrl.noise_wasted_tokens},
                {"facts_in_pool_delta", treat.facts_in_pool - ctrl.facts_in_pool},
                {"facts_recalled_delta", treat.facts_recalled - ctrl.facts_recalled}
            }}
        };

        if (!output_path.empty()) {
            std::filesystem::path p(output_path);
            if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
            std::ofstream ofs(output_path);
            if (!ofs) throw std::runtime_error("Failed to open output JSON: " + output_path);
            ofs << receipt.dump(2) << "\n";
            std::printf("\nWrote receipt to %s\n", output_path.c_str());
        }
        return (false_positives_on_facts == 0) ? 0 : 1;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "[cls-v2-noise-bench] FATAL: %s\n", ex.what());
        return 1;
    }
}
