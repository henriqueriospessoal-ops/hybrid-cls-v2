// SPDX-License-Identifier: MIT
// Exploratory study (m12):
//   Phase 1: High-density CLS-v2 cartridge retention curve
//            (32K & 64K tokens x 10/25/50 unique facts x 2048/4096 ColdSpanPool)
//   Phase 2: RAM KV-state swap (Present Context -> RAM -> 64K Cartridge -> Filter ->
//            Restore Present Context -> SWA Invariance -> Inject Summary -> Final Queries)
//
// Isolated from cls_v2_bench.cpp, cls_v2_hybrid_sim.cpp, and cls_v2_vision_study.cpp.

#include "cls_v2_engine.h"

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
    int id = 0;               // 1..50
    std::string category;     // "KEY", "VAL", "DATE", "REL"
    std::string entity;       // Unique domain/project name (guarantees unique line skeleton!)
    std::string record_line;  // Exact single line placed into the DB
    std::string question;     // Exact query question
    std::string expected;     // Case-insensitive substring expected in pool and answer
};

// 50 deterministic, distinct entities & phrasing variants so normalize_line_skeleton() yields freq == 1.
std::vector<FactRecord> build_fact_catalog() {
    static const std::array<const char *, 50> kEntities = {
        "Aurora Gateway", "Boreal Ledger", "Cascade Broker", "Delta Vault", "Eclipse Mesh",
        "Falcon Registry", "Granite Index", "Helios Switch", "Indigo Router", "Juniper Proxy",
        "Kestrel Engine", "Lagoon Cluster", "Meridian Store", "Nimbus Cache", "Obsidian Relay",
        "Prism Scheduler", "Quartz Pipeline", "Redwood Monitor", "Solstice Bridge", "Tempest Queue",
        "Umber Collector", "Vortex Signer", "Willow Tracker", "Xenon Gateway", "Yarrow Archiver",
        "Zenith Verifier", "Amber Console", "Basalt Sharder", "Cinder Firewall", "Drift Balancer",
        "Ember Ingestor", "Fjord Replicator", "Grove Validator", "Harbor Aggregator", "Ironwood Audit",
        "Jasper Tokenizer", "Kelp Dispatcher", "Loom Telemetry", "Mosaic Compactor", "Nectar Sampler",
        "Opal Orchestrator", "Pinewood Watcher", "Quiver Exporter", "Ridge Allocator", "Slate Profiler",
        "Timber Correlator", "Upland Notifier", "Vale Inspector", "Wren Publisher", "Zircon Resolver"
    };

    static const std::array<const char *, 50> kKeys = {
        "ORION-7419-KXV", "VEGA-2851-MNP", "CYGNUS-9034-QRT", "DRACO-6172-BLW", "LYRA-4508-ZFD",
        "AQUILA-8326-HJC", "SIRIUS-1749-VKP", "ALTAIR-5683-WYN", "RIGEL-3947-GTS", "SPICA-7210-CXB",
        "DENEB-6495-KMQ", "PROCYON-1832-RZL", "CAPELLA-9574-FHD", "ANTARES-4061-JNP", "ARCTURUS-8723-YVW",
        "CANOPUS-2158-TGS", "FOMALHAUT-6892-BXC", "POLLUX-3416-LKR", "CASTOR-7950-MWD", "BELLATRIX-5284-QHF",
        "MINTAKA-1637-ZPJ", "ALNILAM-9370-VNC", "ALNITAK-4821-GYT", "BETELGEUSE-8105-XRS", "SAIPH-2694-KBL",
        "REGULUS-7538-DWM", "ALDEBARAN-3192-JQF", "PLEIADES-6740-HVN", "HYADES-1409-PZC", "MIRFAK-8963-TKL",
        "ALGOL-5217-GRX", "SCHEDAR-9842-FBM", "CAPH-3651-NWD", "RUKBAH-7126-YHJ", "SADR-4389-CVP",
        "ALBIREO-8570-QLT", "TARAZED-2914-KSM", "RASALHAGUE-6305-BZR", "ETAMIN-1782-WFN", "RASTABAN-9436-DXG",
        "KOCHAB-4073-JYC", "PHERKAD-7658-MVR", "DUBHE-2291-HPL", "MERAK-8840-TQB", "PHECDA-5167-KNF",
        "MEGREZ-3734-GZS", "ALIOTH-9102-RDC", "MIZAR-6485-WXT", "ALKAID-1529-YBM", "POLARIS-8397-QKV"
    };

    static const std::array<const char *, 50> kMoney = {
        "482.500,00", "197.800,00", "634.250,00", "318.900,00", "756.400,00",
        "245.150,00", "891.300,00", "163.750,00", "529.600,00", "408.200,00",
        "712.850,00", "284.450,00", "945.100,00", "176.350,00", "603.700,00",
        "359.200,00", "827.650,00", "214.950,00", "568.400,00", "431.800,00",
        "793.250,00", "152.600,00", "689.150,00", "374.500,00", "918.750,00",
        "267.300,00", "542.900,00", "805.450,00", "396.100,00", "621.850,00",
        "189.400,00", "734.650,00", "458.200,00", "962.550,00", "273.800,00",
        "615.350,00", "341.900,00", "879.150,00", "228.700,00", "584.250,00",
        "417.600,00", "763.950,00", "195.200,00", "648.450,00", "329.800,00",
        "854.100,00", "291.650,00", "517.300,00", "742.850,00", "386.500,00"
    };

    static const std::array<const char *, 50> kDates = {
        "2027-08-19", "2027-03-14", "2028-01-27", "2027-11-05", "2028-04-12",
        "2027-06-28", "2028-02-09", "2027-09-30", "2028-05-16", "2027-12-03",
        "2028-07-21", "2027-04-07", "2028-03-25", "2027-10-18", "2028-06-02",
        "2027-05-23", "2028-08-11", "2027-07-04", "2028-09-29", "2027-02-15",
        "2028-10-14", "2027-01-31", "2028-11-08", "2027-03-22", "2028-12-19",
        "2027-08-06", "2028-01-13", "2027-11-24", "2028-04-30", "2027-06-11",
        "2028-02-28", "2027-09-09", "2028-05-27", "2027-12-17", "2028-07-05",
        "2027-04-20", "2028-03-08", "2027-10-02", "2028-06-15", "2027-05-09",
        "2028-08-23", "2027-07-18", "2028-09-12", "2027-02-03", "2028-10-26",
        "2027-01-19", "2028-11-21", "2027-03-06", "2028-12-04", "2027-08-27"
    };

    static const std::array<const char *, 50> kPeople = {
        "Camila Vasconcelos", "Rafael Nogueira", "Beatriz Azevedo", "Thiago Mendonca", "Fernanda Alencar",
        "Gustavo Peixoto", "Larissa Cavalcanti", "Eduardo Barros", "Mariana Teixeira", "Lucas Monteiro",
        "Isabela Duarte", "Henrique Siqueira", "Gabriela Tavares", "Matheus Rezende", "Juliana Pacheco",
        "Bruno Albuquerque", "Amanda Freitas", "Felipe Lacerda", "Natasha Guedes", "Diego Santoro",
        "Carolina Fonseca", "Rodrigo Andrade", "Priscila Moreira", "Vitor Nascimento", "Renata Campos",
        "Marcelo Ribeiro", "Vanessa Moraes", "Andre Carvalho", "Tatiana Martins", "Caio Fernandes",
        "Leticia Rocha", "Danilo Vieira", "Patrícia Batista", "Leonardo Cunha", "Sabrina Mendes",
        "Fabio Correia", "Monique Oliveira", "Samuel Castro", "Bianca Barbosa", "Otavio Pinto",
        "Clarissa Araujo", "Murilo Cardoso", "Aline Pereira", "Igor Silveira", "Helena Soares",
        "Pedro Lopes", "Evelyn Ramos", "Arthur Gomes", "Nicole Dias", "Daniela Souza"
    };

    // Distinct phrasing prefixes per slot ensure zero skeleton collision even within the same category.
    static const std::array<const char *, 13> kKeyVerbs = {
        "AUTH-KEY for", "ROTATION-TOKEN assigned to", "SIGNING-CODE registered for", "ACCESS-PASS reserved on",
        "VAULT-KEY provisioned for", "TRUST-SECRET issued to", "MASTER-PIN bound to", "CLUSTER-KEY active for",
        "AUDIT-TOKEN linked to", "BRIDGE-KEY deployed on", "HANDSHAKE-CODE verified for", "SEAL-TOKEN active on",
        "FAILOVER-KEY stored for"
    };
    static const std::array<const char *, 13> kValVerbs = {
        "CAPEX-LIMIT approved for", "BUDGET-CEILING authorized on", "ANNUAL-QUOTA granted to", "RESERVE-CAP locked for",
        "SPEND-LIMIT ratified on", "HARDWARE-BUDGET set for", "INDEMNITY-CAP assigned to", "ESCROW-FLOOR fixed for",
        "TREASURY-CAP approved on", "LIABILITY-CEILING bound to", "ALLOCATION-LIMIT opened for", "CREDIT-LINE reserved on",
        "OPERATING-CAP confirmed for"
    };
    static const std::array<const char *, 13> kDateVerbs = {
        "CUTOVER-DATE scheduled for", "MIGRATION-DEADLINE fixed on", "FREEZE-DATE declared for", "LAUNCH-WINDOW set on",
        "DECOMMISSION-DAY booked for", "RENEWAL-DATE logged on", "AUDIT-DEADLINE locked for", "ROLLOUT-DATE confirmed on",
        "COMPLIANCE-DATE marked for", "FAILOVER-DRILL slated on", "SNAPSHOT-DATE pinned for", "ARCHIVE-DATE queued on",
        "CERTIFICATION-DAY booked for"
    };
    static const std::array<const char *, 13> kRelVerbs = {
        "INCIDENT-LEAD designated for", "PRIMARY-OWNER named on", "ONCALL-CAPTAIN assigned to", "ESCALATION-CONTACT set for",
        "SECURITY-STEWARD bound to", "RELEASE-MANAGER chosen for", "SERVICE-CUSTODIAN named on", "POSTMORTEM-CHAIR listed for",
        "DEPUTY-ARCHITECT assigned to", "COMPLIANCE-OFFICER linked to", "BACKUP-MAINTAINER named for", "DUTY-DIRECTOR chosen on",
        "PLATFORM-SPONSOR listed for"
    };

    std::vector<FactRecord> out;
    out.reserve(50);
    for (int i = 0; i < 50; ++i) {
        FactRecord f;
        f.id = i + 1;
        f.entity = kEntities[static_cast<size_t>(i)];
        const int cat = i % 4;
        const size_t vi = static_cast<size_t>((i / 4) % 13);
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
        "Numerical parity suites compare reduced floating-point statistics row by row against reference double-checked baselines. Small deviations within expected single-precision rounding tolerances confirm that optimizations preserve downstream ranking decisions.\n",
        "Operational readiness drills verify backup restoration speeds periodically rather than trusting static archival logs. Measuring both snapshot serialization size and deserialization bandwidth reveals whether disk offloading or RAM swapping better suits interactive budgets.\n",
        "Load-shedding thresholds protect shared inference workers from sudden bursts of oversized attachments. Redirecting bulky documents through a dedicated summarization path prevents transient inputs from evicting active conversation context.\n",
        "Structured logging conventions standardize timestamp precision, subsystem tags, and request correlation identifiers across services. Consistent schemas make automated anomaly filters reliable without requiring brittle domain-specific regular expressions.\n",
        "Energy profiling tests demonstrate that sparse mixture-of-experts architectures activate only a small fraction of feed-forward parameters per token. Lower active arithmetic intensity translates directly into higher generation throughput and cooler sustained operation.\n",
        "Quantitative retention experiments examine how competing records interact inside bounded context budgets. Separating boilerplate line demotion from final top-k truncation stops repetitive operational notices from starving rare factual entries.\n",
        "Client retry policies combine jittered exponential backoff with idempotency keys so transient socket timeouts never duplicate ledger mutations. Circuit breakers pause upstream calls cleanly when downstream error ratios rise above safe margins.\n",
        "Capacity planners model growth by combining average daily session volume with conservative headroom for multi-document agent bursts. Validating worst-case memory footprints early avoids unpleasant out-of-memory surprises during peak usage.\n",
        "Quality assurance pipelines pair synthetic needle-in-a-haystack checks with realistic prose narratives to ensure extraction algorithms behave robustly outside sterile unit fixtures. Tracking accuracy separately by category exposes blind spots in numerical or date literals.\n",
        "Documentation hygiene practices keep benchmark receipts reproducible by recording runtime flags, quantization formats, device topologies, and exact software commits alongside summarized tables and architectural trade-offs.\n",
        "Long-horizon software engineering notes emphasize isolating experimental modules behind clean public APIs. Keeping core tensor libraries untouched simplifies upstream rebasing and lets multiple GPU backends share identical domain logic.\n",
        "Periodic archive consolidation reviews identify stale configuration stubs and outdated runbooks that no longer reflect active hardware layouts. Removing obsolete chatter lowers cognitive load for human maintainers and automated retrieval systems alike.\n"
    };
    return kProse;
}

std::string build_filler_block(int block_idx) {
    const auto & prose = get_prose_paragraphs();
    std::string s;
    s += prose[static_cast<size_t>(block_idx) % prose.size()];
    if (block_idx % 2 == 0) {
        // Repeating operational telemetry skeleton lines (exercise Stage 1 v2 skeleton dedup!)
        for (int r = 0; r < 2; ++r) {
            const int seq = block_idx * 3 + r + 100;
            s += "Operational telemetry note #" + std::to_string(seq)
               + ": shard " + std::to_string((seq % 8) + 1)
               + " nominal, queue drained, retries=0, latency=12."
               + std::to_string(seq % 9) + "ms.\n";
        }
    }
    return s;
}

struct GeneratedDoc {
    std::string text;
    std::vector<int32_t> tokens;
    std::vector<size_t> c0;
    std::vector<size_t> c1;
    std::vector<FactRecord> facts;
    int fact_max_skel_freq = 0;
};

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

GeneratedDoc build_synthetic_db(
    const cls_v2::CLSV2Engine & engine,
    const std::vector<FactRecord> & catalog,
    int target_tokens,
    int n_facts,
    int min_skel_len) {
    GeneratedDoc doc;
    doc.facts.assign(catalog.begin(), catalog.begin() + n_facts);

    const std::string header = "<bos><|turn>user\n[SYSTEM ARCHIVE DATABASE]\n";
    std::vector<size_t> tmp0, tmp1;
    const int header_toks = static_cast<int>(engine.tokenize_with_offsets(header, false, true, tmp0, tmp1).size());

    // Precompute rough token lengths for filler blocks to place facts evenly from ~2% to ~96%.
    std::vector<std::string> fillers;
    std::vector<int> filler_toks;
    fillers.reserve(52);
    filler_toks.reserve(52);
    for (int i = 0; i < 52; ++i) {
        std::string fb = build_filler_block(i);
        int ft = static_cast<int>(engine.tokenize_with_offsets(fb, false, true, tmp0, tmp1).size());
        fillers.push_back(std::move(fb));
        filler_toks.push_back(std::max(1, ft));
    }

    std::string text = header;
    int est_toks = header_toks;
    int f_cursor = 0;

    auto append_filler_until = [&](int desired_toks) {
        while (est_toks < desired_toks) {
            const int idx = f_cursor % static_cast<int>(fillers.size());
            if (est_toks + filler_toks[static_cast<size_t>(idx)] > desired_toks && desired_toks - est_toks < filler_toks[static_cast<size_t>(idx)] / 2) {
                break;
            }
            text += fillers[static_cast<size_t>(idx)];
            est_toks += filler_toks[static_cast<size_t>(idx)];
            ++f_cursor;
        }
    };

    const int start_pos = static_cast<int>(std::llround(target_tokens * 0.02));
    const int end_pos = static_cast<int>(std::llround(target_tokens * 0.96));
    const double step = (n_facts > 1)
        ? static_cast<double>(end_pos - start_pos) / static_cast<double>(n_facts - 1)
        : 0.0;

    for (int k = 0; k < n_facts; ++k) {
        const int target_pos = start_pos + static_cast<int>(std::llround(step * k));
        append_filler_until(target_pos);
        text += doc.facts[static_cast<size_t>(k)].record_line;
        est_toks += static_cast<int>(engine.tokenize_with_offsets(doc.facts[static_cast<size_t>(k)].record_line, false, true, tmp0, tmp1).size());
    }

    // Top off to target_tokens with prose/telemetry filler.
    while (est_toks < target_tokens - 64) {
        const int idx = f_cursor % static_cast<int>(fillers.size());
        text += fillers[static_cast<size_t>(idx)];
        est_toks += filler_toks[static_cast<size_t>(idx)];
        ++f_cursor;
    }

    // Fine-tune exact token count against real tokenizer.
    doc.tokens = engine.tokenize_with_offsets(text, false, true, doc.c0, doc.c1);
    while (static_cast<int>(doc.tokens.size()) < target_tokens) {
        const std::string & p = get_prose_paragraphs()[static_cast<size_t>(f_cursor) % get_prose_paragraphs().size()];
        ++f_cursor;
        text += p;
        doc.tokens = engine.tokenize_with_offsets(text, false, true, doc.c0, doc.c1);
    }
    if (static_cast<int>(doc.tokens.size()) > target_tokens) {
        // Safely trim only trailing filler bytes strictly after the last fact line.
        const std::string & last_fact = doc.facts.back().record_line;
        const size_t min_keep_bytes = text.rfind(last_fact) + last_fact.size();
        const int excess = static_cast<int>(doc.tokens.size()) - target_tokens;
        const size_t cut_tok = static_cast<size_t>(target_tokens);
        if (cut_tok < doc.c0.size() && doc.c0[cut_tok] >= min_keep_bytes) {
            text.resize(doc.c0[cut_tok]);
            doc.tokens = engine.tokenize_with_offsets(text, false, true, doc.c0, doc.c1);
        }
        // If boundary merge left +/- 1 token, pad or pop tail safely.
        while (static_cast<int>(doc.tokens.size()) > target_tokens) {
            size_t nl = text.rfind('\n', text.size() > 1 ? text.size() - 2 : 0);
            if (nl == std::string::npos || nl + 1 <= min_keep_bytes) break;
            text.resize(nl + 1);
            doc.tokens = engine.tokenize_with_offsets(text, false, true, doc.c0, doc.c1);
        }
        if (static_cast<int>(doc.tokens.size()) < target_tokens) {
            std::string pad;
            const int need = target_tokens - static_cast<int>(doc.tokens.size());
            for (int i = 0; i < need; ++i) pad += " ok";
            text += pad + "\n";
            doc.tokens = engine.tokenize_with_offsets(text, false, true, doc.c0, doc.c1);
            while (static_cast<int>(doc.tokens.size()) > target_tokens && text.size() > min_keep_bytes + 4) {
                text.pop_back();
                doc.tokens = engine.tokenize_with_offsets(text, false, true, doc.c0, doc.c1);
            }
        }
        (void) excess;
    }

    doc.text = std::move(text);
    doc.fact_max_skel_freq = check_fact_max_skel_freq(doc.text, doc.facts, min_skel_len);
    return doc;
}

struct PackedCartridge {
    std::vector<int32_t> tokens;
    std::string text;
    int budget_tokens = 0;
    int retained_spans = 0;
    int candidate_count = 0;
    int facts_in_pool = 0;
    std::vector<int> present_fact_indices;
};

PackedCartridge pack_cartridge_from_candidates(
    const cls_v2::CLSV2Engine & engine,
    const std::vector<int32_t> & doc_tokens,
    const std::vector<cls_v2::CandidateSpan> & candidates,
    const std::vector<FactRecord> & facts,
    int budget_tokens,
    int max_spans) {
    PackedCartridge cart;
    cart.budget_tokens = budget_tokens;
    cart.candidate_count = static_cast<int>(candidates.size());

    std::vector<size_t> t0, t1;
    const std::string prefix_str = "<bos><|turn>user\n[CLS-V2 CARTRIDGE ARCHIVE]\n";
    auto prefix_toks = engine.tokenize_with_offsets(prefix_str, false, true, t0, t1);
    auto nl_toks = engine.tokenize_with_offsets("\n", false, true, t0, t1);
    const int32_t sep_tok = nl_toks.empty() ? static_cast<int32_t>(0) : nl_toks[0];
    const int32_t bos = static_cast<int32_t>(engine.bos_token());

    const int L = static_cast<int>(doc_tokens.size());
    const int usable_budget = std::max(0, budget_tokens - static_cast<int>(prefix_toks.size()));

    std::vector<uint8_t> used(static_cast<size_t>(L), 0u);
    std::vector<std::pair<int, int>> selected;
    selected.reserve(static_cast<size_t>(max_spans));
    int remaining = usable_budget;

    for (const auto & cand : candidates) {
        if (static_cast<int>(selected.size()) >= max_spans) break;
        int a = std::max(0, std::min(L, cand.start_tok));
        int b = std::max(a, std::min(L, cand.end_tok));
        while (a < b && (doc_tokens[static_cast<size_t>(a)] == bos || used[static_cast<size_t>(a)])) {
            ++a;
        }
        while (b > a && (doc_tokens[static_cast<size_t>(b - 1)] == bos || used[static_cast<size_t>(b - 1)])) {
            --b;
        }
        const int span_len = b - a;
        if (span_len < (cand.is_critical ? 1 : 3)) continue;

        int overlap_cnt = 0;
        for (int i = a; i < b; ++i) overlap_cnt += used[static_cast<size_t>(i)];
        if (static_cast<float>(overlap_cnt) / static_cast<float>(span_len) >= (cand.is_critical ? 0.99f : 0.70f)) {
            continue;
        }
        const int sep_cost = selected.empty() ? 0 : 1;
        const int needed = span_len + sep_cost;
        if (needed <= remaining) {
            selected.emplace_back(a, b);
            for (int i = a; i < b; ++i) used[static_cast<size_t>(i)] = 1u;
            remaining -= needed;
        }
    }

    std::sort(selected.begin(), selected.end());
    cart.retained_spans = static_cast<int>(selected.size());

    cart.tokens = prefix_toks;
    cart.tokens.reserve(static_cast<size_t>(budget_tokens));
    for (size_t s = 0; s < selected.size(); ++s) {
        if (s > 0) cart.tokens.push_back(sep_tok);
        auto [a, b] = selected[s];
        for (int i = a; i < b; ++i) {
            if (doc_tokens[static_cast<size_t>(i)] != bos) {
                cart.tokens.push_back(doc_tokens[static_cast<size_t>(i)]);
            }
        }
    }
    if (static_cast<int>(cart.tokens.size()) > budget_tokens) {
        cart.tokens.resize(static_cast<size_t>(budget_tokens));
    }

    cart.text = engine.detokenize(cart.tokens);
    const std::string low_cart = to_lower(cart.text);
    for (size_t fi = 0; fi < facts.size(); ++fi) {
        if (low_cart.find(to_lower(facts[fi].expected)) != std::string::npos) {
            cart.facts_in_pool++;
            cart.present_fact_indices.push_back(static_cast<int>(fi));
        }
    }
    return cart;
}

int count_stock_m9_pool_retained(
    const cls_v2::CLSV2Engine & engine,
    const cls_v2::TokenSalienceSignals & sig,
    const GeneratedDoc & doc,
    const std::vector<uint8_t> & ends_line,
    const std::vector<uint8_t> & is_bp,
    const cls_v2::SalienceConfig & stock_cfg) {
    auto cands = cls_v2::extract_intrinsic_candidates(
        sig, doc.tokens, stock_cfg,
        ends_line.empty() ? nullptr : &ends_line,
        is_bp.empty() ? nullptr : &is_bp,
        doc.text.empty() ? nullptr : &doc.text,
        &doc.c0, &doc.c1);
    cands = cls_v2::demote_template_boilerplate(
        std::move(cands), doc.text, doc.tokens, &doc.c0, &doc.c1, stock_cfg.min_skel_len, stock_cfg.max_candidates);
    auto packed = cls_v2::select_and_pack_hippocampus(
        doc.tokens, cands, sig.is_noise, sig.noise_shed_ratio, stock_cfg, 128);
    const std::string low_p = to_lower(engine.detokenize(packed.tokens));
    int hit = 0;
    for (const auto & f : doc.facts) {
        if (low_p.find(to_lower(f.expected)) != std::string::npos) {
            ++hit;
        }
    }
    return hit;
}

std::string build_present_context(const cls_v2::CLSV2Engine & engine, int target_tokens, int & out_p1_tok, int & out_p2_tok) {
    std::vector<size_t> t0, t1;
    const auto & prose = get_prose_paragraphs();
    std::string text = "<bos><|turn>user\n[ACTIVE SESSION CONTEXT]\n"
                       "We are working on a live workstation diagnostics session. Keep track of these details carefully.\n";
    int idx = 0;
    // Grow to ~500 tokens before PRESENT-1 (outside 1024-token SWA window).
    while (static_cast<int>(engine.tokenize_with_offsets(text, false, true, t0, t1).size()) < 480) {
        text += "Session note " + std::to_string(idx + 1) + ": " + prose[static_cast<size_t>(idx) % prose.size()];
        ++idx;
    }
    out_p1_tok = static_cast<int>(engine.tokenize_with_offsets(text, false, true, t0, t1).size());
    text += "IMPORTANT SESSION FACT: The active deployment codename for this session is PROJETO-SOLSTICIO-77.\n";

    // Grow to ~2600 tokens before PRESENT-2 (inside 1024-token SWA window).
    while (static_cast<int>(engine.tokenize_with_offsets(text, false, true, t0, t1).size()) < target_tokens - 420) {
        text += "Session note " + std::to_string(idx + 1) + ": " + prose[static_cast<size_t>(idx) % prose.size()];
        ++idx;
    }
    out_p2_tok = static_cast<int>(engine.tokenize_with_offsets(text, false, true, t0, t1).size());
    text += "IMPORTANT SESSION FACT: The local telemetry server port for this session is 8742 and the alert channel is #ops-aurora.\n";

    while (static_cast<int>(engine.tokenize_with_offsets(text, false, true, t0, t1).size()) < target_tokens - 60) {
        text += "Closing session note " + std::to_string(idx + 1) + ": " + prose[static_cast<size_t>(idx) % prose.size()];
        ++idx;
    }
    return text;
}

} // namespace

int main(int argc, char ** argv) {
    cls_v2::CLSV2EngineConfig cfg;
    cfg.n_ctx = 8192;
    cfg.micro_batch = 512;
    cfg.chunk_size = 1024;
    cfg.n_threads = 8;
    cfg.gpu_reduce = true;
    bool swap_only = false;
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
        else if (arg == "--swap-only") swap_only = true;
        else if (arg == "--output") output_path = next();
        else if (arg == "--help" || arg == "-h") {
            std::printf("Usage: llama-cls-v2-cartridge-study --model PATH [--device ...] [--tensor-split ...] [--main-gpu N] [--kv-q4] [--fa on|off|auto] [--micro-batch 512] [--chunk-size 1024] [--ctx 8192] [--threads 8] [--swap-only] [--output JSON]\n");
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
        const auto catalog = build_fact_catalog();

        json receipt;
        receipt["experiment"] = "m12_cartridge_density_and_swap";
        receipt["devices"] = engine.loaded_devices();
        receipt["tensor_split"] = cfg.tensor_split_csv;
        receipt["main_gpu"] = cfg.main_gpu;
        receipt["n_ctx"] = cfg.n_ctx;
        receipt["micro_batch"] = cfg.micro_batch;
        receipt["chunk_size"] = cfg.chunk_size;
        receipt["kv_cache_type"] = cfg.kv_q4_0 ? "q4_0" : "f16";
        receipt["flash_attn"] = (cfg.flash_attn == 1) ? "on" : ((cfg.flash_attn == 0) ? "off" : "auto");
        receipt["gpu_reduce"] = engine.gpu_reduce_active();

        // Stock m9 config for diagnostic comparison
        cls_v2::SalienceConfig stock_cfg = cfg.salience;

        // Cartridge-scaled peak budgets (bounded by 2048/4096 token budget instead of stock 24-span cap)
        cls_v2::SalienceConfig cart_cfg = cfg.salience;
        cart_cfg.max_macro_peaks = 96;
        cart_cfg.max_micro_peaks = 96;
        cart_cfg.max_fork_peaks = 48;
        cart_cfg.max_violation_peaks = 48;
        cart_cfg.max_candidates = 192;

        // Keep 64K cartridges for Phase 2 swap
        struct SavedCartPair {
            int n_facts = 0;
            std::vector<FactRecord> facts;
            PackedCartridge cart_2k;
            PackedCartridge cart_4k;
            std::vector<int> shared_three_indices;
        };
        SavedCartPair saved_64k_50, saved_64k_25, saved_64k_10;

        auto pick_three_shared = [](const std::vector<FactRecord> & facts,
                                    const PackedCartridge & c2,
                                    const PackedCartridge & c4) -> std::vector<int> {
            std::unordered_set<int> s2(c2.present_fact_indices.begin(), c2.present_fact_indices.end());
            std::vector<int> shared;
            for (int idx : c4.present_fact_indices) {
                if (s2.count(idx)) shared.push_back(idx);
            }
            // Prefer 1 KEY, 1 VAL or DATE, 1 REL
            int idx_key = -1, idx_vd = -1, idx_rel = -1;
            for (int idx : shared) {
                const auto & cat = facts[static_cast<size_t>(idx)].category;
                if (idx_key < 0 && cat == "KEY") idx_key = idx;
                else if (idx_vd < 0 && (cat == "VAL" || cat == "DATE")) idx_vd = idx;
                else if (idx_rel < 0 && cat == "REL") idx_rel = idx;
            }
            std::vector<int> picked;
            for (int x : {idx_key, idx_vd, idx_rel}) {
                if (x >= 0) picked.push_back(x);
            }
            for (int idx : shared) {
                if (picked.size() >= 3) break;
                if (std::find(picked.begin(), picked.end(), idx) == picked.end()) {
                    picked.push_back(idx);
                }
            }
            return picked;
        };

        // ============================================================
        // PHASE 1: High-Density Retention Curve (skipped with --swap-only)
        // ============================================================
        json j_density = json::array();
        const SavedCartPair * chosen_pair = nullptr;

        if (!swap_only) {
            std::printf("\n============================================================\n");
            std::printf("PHASE 1: High-Density Cartridge Retention Curve (32K & 64K)\n");
            std::printf("============================================================\n");

            const std::vector<int> doc_sizes = {32768, 65536};
            const std::vector<int> fact_counts = {10, 25, 50};
            const std::vector<std::pair<int, int>> pool_configs = {{2048, 96}, {4096, 192}}; // {budget_tok, max_spans}

        for (int target_toks : doc_sizes) {
            for (int n_facts : fact_counts) {
                std::printf("\n--- Generating doc=%d tok, n_facts=%d ---\n", target_toks, n_facts);
                auto doc = build_synthetic_db(engine, catalog, target_toks, n_facts, cart_cfg.min_skel_len);
                std::printf("  doc_tokens=%zu bytes=%zu fact_max_skel_freq=%d\n",
                            doc.tokens.size(), doc.text.size(), doc.fact_max_skel_freq);
                if (doc.fact_max_skel_freq > 1) {
                    throw std::runtime_error("Synthetic fact skeleton collision detected! max_freq=" + std::to_string(doc.fact_max_skel_freq));
                }

                // Run Stage 1 v2 ONCE per (doc_size, n_facts) document!
                auto raw_res = engine.compute_raw_salience(doc.tokens, /*clear_all_memory=*/true);
                const double stage1_tok_s = (raw_res.stage1_ms > 0.0)
                    ? (static_cast<double>(doc.tokens.size()) * 1000.0 / raw_res.stage1_ms)
                    : 0.0;
                std::printf("  Stage 1 v2: %.1f ms (%.1f tok/s, reduce_cpu=%.1f ms, chunks=%d, ubatches=%d, fb=%d)\n",
                            raw_res.stage1_ms, stage1_tok_s, raw_res.reduce_cpu_ms,
                            raw_res.num_chunks, raw_res.num_micro_batches, raw_res.cpu_fallback_ubatches);

                auto sig = cls_v2::build_salience_signals(raw_res.raw, doc.tokens, doc.text, engine.vocab_size(), cart_cfg);
                auto ends_line = cls_v2::build_token_ends_line(doc.text, static_cast<int>(doc.tokens.size()), &doc.c0, &doc.c1);
                auto is_bp = cls_v2::build_token_is_boilerplate_line(doc.text, static_cast<int>(doc.tokens.size()), &doc.c0, &doc.c1, cart_cfg.min_skel_len, 3);

                // Stock m9 diagnostic (CPU-only)
                const int stock_m9_retained = count_stock_m9_pool_retained(engine, sig, doc, ends_line, is_bp, stock_cfg);

                // Cartridge-scaled candidate extraction + skeleton boilerplate demotion
                auto cands = cls_v2::extract_intrinsic_candidates(
                    sig, doc.tokens, cart_cfg,
                    ends_line.empty() ? nullptr : &ends_line,
                    is_bp.empty() ? nullptr : &is_bp,
                    doc.text.empty() ? nullptr : &doc.text,
                    &doc.c0, &doc.c1);
                cands = cls_v2::demote_template_boilerplate(
                    std::move(cands), doc.text, doc.tokens, &doc.c0, &doc.c1, cart_cfg.min_skel_len, cart_cfg.max_candidates);
                std::printf("  candidates=%zu is_calibrated=%d noise_shed=%.4f stock_m9_1536_retained=%d/%d\n",
                            cands.size(), sig.is_calibrated ? 1 : 0, sig.noise_shed_ratio, stock_m9_retained, n_facts);

                PackedCartridge cart_2k_copy, cart_4k_copy;

                for (auto [pool_budget, max_spans] : pool_configs) {
                    auto cart = pack_cartridge_from_candidates(engine, doc.tokens, cands, doc.facts, pool_budget, max_spans);
                    const double mat_ms = engine.reset_session_kv(cart.tokens);

                    std::vector<double> ttfts, q_ms_vec, dec_tps;
                    int recalled = 0;
                    std::unordered_map<std::string, int> cat_total, cat_in_pool, cat_recalled;
                    json j_missed = json::array();

                    std::unordered_set<int> in_pool_set(cart.present_fact_indices.begin(), cart.present_fact_indices.end());

                    for (int fi = 0; fi < n_facts; ++fi) {
                        const auto & f = doc.facts[static_cast<size_t>(fi)];
                        cat_total[f.category]++;
                        const bool in_pool = (in_pool_set.count(fi) > 0);
                        if (in_pool) cat_in_pool[f.category]++;

                        const std::string q_str = "\n\n" + f.question + "<turn|>\n<|turn>model\n";
                        std::vector<size_t> qc0, qc1;
                        auto q_toks = engine.tokenize_with_offsets(q_str, false, true, qc0, qc1);
                        auto qr = engine.query(q_toks, 32, stops);
                        const std::string cleaned = trim(strip_thought_tags(qr.raw_output));

                        ttfts.push_back(qr.ttft_ms);
                        q_ms_vec.push_back(qr.query_ms);
                        const double dtps = compute_decode_tok_s(qr);
                        if (dtps > 0.0) dec_tps.push_back(dtps);

                        const bool hit = (to_lower(cleaned).find(to_lower(f.expected)) != std::string::npos);
                        if (hit) {
                            ++recalled;
                            cat_recalled[f.category]++;
                        } else {
                            j_missed.push_back({
                                {"id", f.id},
                                {"category", f.category},
                                {"entity", f.entity},
                                {"in_pool", in_pool},
                                {"expected", f.expected},
                                {"got", cleaned.substr(0, 80)}
                            });
                        }
                    }

                    const double pool_rate = static_cast<double>(cart.facts_in_pool) / static_cast<double>(n_facts);
                    const double recall_rate = static_cast<double>(recalled) / static_cast<double>(n_facts);
                    std::printf("  [doc=%dK facts=%d pool=%d] tok=%zu spans=%d mat=%.1fms | pool=%d/%d (%.1f%%) | recall=%d/%d (%.1f%%) | ttft=%.1fms dec=%.1ftok/s\n",
                                target_toks / 1024, n_facts, pool_budget, cart.tokens.size(), cart.retained_spans, mat_ms,
                                cart.facts_in_pool, n_facts, pool_rate * 100.0,
                                recalled, n_facts, recall_rate * 100.0,
                                vec_mean(ttfts), vec_mean(dec_tps));

                    json j_cat = json::object();
                    for (const char * cname : {"KEY", "VAL", "DATE", "REL"}) {
                        j_cat[cname] = {
                            {"total", cat_total[cname]},
                            {"in_pool", cat_in_pool[cname]},
                            {"recalled", cat_recalled[cname]}
                        };
                    }

                    j_density.push_back({
                        {"doc_target_tokens", target_toks},
                        {"doc_tokens", static_cast<int>(doc.tokens.size())},
                        {"n_facts", n_facts},
                        {"pool_budget", pool_budget},
                        {"max_spans", max_spans},
                        {"fact_max_skel_freq", doc.fact_max_skel_freq},
                        {"stage1_ms", raw_res.stage1_ms},
                        {"stage1_tok_per_s", stage1_tok_s},
                        {"reduce_cpu_ms", raw_res.reduce_cpu_ms},
                        {"num_chunks", raw_res.num_chunks},
                        {"num_micro_batches", raw_res.num_micro_batches},
                        {"cpu_fallback_ubatches", raw_res.cpu_fallback_ubatches},
                        {"noise_shed_ratio", sig.noise_shed_ratio},
                        {"is_calibrated", sig.is_calibrated},
                        {"stock_m9_1536_pool_retained", stock_m9_retained},
                        {"candidate_count", cart.candidate_count},
                        {"cartridge_tokens", static_cast<int>(cart.tokens.size())},
                        {"retained_spans", cart.retained_spans},
                        {"materialize_ms", mat_ms},
                        {"facts_in_pool", cart.facts_in_pool},
                        {"pool_retention_rate", pool_rate},
                        {"facts_recalled", recalled},
                        {"llm_recall_rate", recall_rate},
                        {"mean_ttft_ms", vec_mean(ttfts)},
                        {"mean_query_ms", vec_mean(q_ms_vec)},
                        {"mean_decode_tok_per_s", vec_mean(dec_tps)},
                        {"by_category", j_cat},
                        {"missed_sample_count", static_cast<int>(j_missed.size())},
                        {"missed", j_missed}
                    });

                    if (pool_budget == 2048) cart_2k_copy = cart;
                    if (pool_budget == 4096) cart_4k_copy = cart;
                }

                if (target_toks == 65536) {
                    SavedCartPair pair;
                    pair.n_facts = n_facts;
                    pair.facts = doc.facts;
                    pair.cart_2k = std::move(cart_2k_copy);
                    pair.cart_4k = std::move(cart_4k_copy);
                    pair.shared_three_indices = pick_three_shared(pair.facts, pair.cart_2k, pair.cart_4k);
                    if (n_facts == 50) saved_64k_50 = std::move(pair);
                    else if (n_facts == 25) saved_64k_25 = std::move(pair);
                    else if (n_facts == 10) saved_64k_10 = std::move(pair);
                }
            }
        }
        }
        receipt["phase1_density_curve"] = j_density;

        if (swap_only) {
            auto make_synth_cart = [&](int target_toks) -> PackedCartridge {
                std::string text = "<bos><|turn>user\n[CLS-V2 CARTRIDGE ARCHIVE]\n";
                for (int k = 0; k < 50; ++k) {
                    text += catalog[static_cast<size_t>(k)].record_line;
                }
                const auto & prose = get_prose_paragraphs();
                std::vector<size_t> t0, t1;
                int p = 0;
                while (static_cast<int>(engine.tokenize_with_offsets(text, false, true, t0, t1).size()) < target_toks - 60) {
                    text += prose[static_cast<size_t>(p) % prose.size()];
                    ++p;
                }
                PackedCartridge c;
                c.budget_tokens = target_toks;
                c.tokens = engine.tokenize_with_offsets(text, false, true, t0, t1);
                if (static_cast<int>(c.tokens.size()) > target_toks) {
                    c.tokens.resize(static_cast<size_t>(target_toks));
                }
                c.text = engine.detokenize(c.tokens);
                c.retained_spans = 50;
                c.facts_in_pool = 50;
                for (int k = 0; k < 50; ++k) c.present_fact_indices.push_back(k);
                return c;
            };
            saved_64k_50.n_facts = 50;
            saved_64k_50.facts = catalog;
            saved_64k_50.cart_2k = make_synth_cart(2019);
            saved_64k_50.cart_4k = make_synth_cart(3842);
            // Match exact target facts from full m12 run: Aurora Gateway (0), Boreal Ledger (1), Delta Vault (3).
            saved_64k_50.shared_three_indices = {0, 1, 3};
            chosen_pair = &saved_64k_50;
        } else {
            // Choose 64K cartridge for Phase 2: prefer 64K x 50 if >=3 shared facts, else 64K x 25, else 64K x 10.
            if (saved_64k_50.shared_three_indices.size() >= 3) chosen_pair = &saved_64k_50;
            else if (saved_64k_25.shared_three_indices.size() >= 3) chosen_pair = &saved_64k_25;
            else if (saved_64k_10.shared_three_indices.size() >= 3) chosen_pair = &saved_64k_10;
            else throw std::runtime_error("Could not find 3 shared facts present in both 2K and 4K 64K-source cartridges");
        }

        // ============================================================
        // PHASE 2: Context Swap via RAM + SWA Invariance
        // ============================================================
        std::printf("\n============================================================\n");
        std::printf("PHASE 2: Context Swap via RAM + SWA Invariance (src=64K x %d)\n", chosen_pair->n_facts);
        std::printf("============================================================\n");

        std::vector<FactRecord> swap_facts;
        for (int idx : chosen_pair->shared_three_indices) {
            swap_facts.push_back(chosen_pair->facts[static_cast<size_t>(idx)]);
            std::printf("  Target DB fact: [%s] %s -> %s\n",
                        swap_facts.back().category.c_str(),
                        swap_facts.back().entity.c_str(),
                        swap_facts.back().expected.c_str());
        }

        // Diagnostic Check 2 — Short-context swap (< n_swa=1024, zero SWA cell pruning by state_write)
        std::vector<size_t> qc0, qc1;
        const std::string q_ref_str =
            "\n\nList the active deployment codename, the local telemetry server port, and the alert channel from this session. Keep it concise.<turn|>\n<|turn>model\n";
        auto q_ref_toks = engine.tokenize_with_offsets(q_ref_str, false, true, qc0, qc1);

        std::string short_text = "<bos><|turn>user\n[SHORT SESSION CONTEXT]\n";
        short_text += "IMPORTANT SESSION FACT: The active deployment codename for this session is PROJETO-SOLSTICIO-77.\n";
        {
            const auto & prose = get_prose_paragraphs();
            int si = 0;
            while (static_cast<int>(engine.tokenize_with_offsets(short_text, false, true, qc0, qc1).size()) < 820) {
                short_text += prose[static_cast<size_t>(si) % prose.size()];
                ++si;
            }
        }
        short_text += "IMPORTANT SESSION FACT: The local telemetry server port for this session is 8742 and the alert channel is #ops-aurora.\n";
        auto short_tokens = engine.tokenize_with_offsets(short_text, false, true, qc0, qc1);
        engine.reset_session_kv(short_tokens);
        auto qs_before = engine.query(q_ref_toks, 48, stops);
        auto short_snap = engine.save_session_kv_state();
        engine.restore_session_kv_state(short_snap);
        auto qs_after = engine.query(q_ref_toks, 48, stops);
        const double short_swap_max_logit_diff = std::fabs(static_cast<double>(qs_after.first_token_logit) - static_cast<double>(qs_before.first_token_logit));
        const bool short_swap_top8_match = (qs_after.top8_checksum == qs_before.top8_checksum);
        const bool short_swap_gen_exact = (qs_after.generated_tokens == qs_before.generated_tokens);
        std::printf("  Short-context (<1024) swap diag: tokens=%zu kv=%.2f MiB max_logit_diff=%.8f top1=%d->%d top8=%d gen_exact=%d\n",
                    short_tokens.size(), static_cast<double>(short_snap.state_bytes.size()) / (1024.0 * 1024.0),
                    short_swap_max_logit_diff, qs_before.first_token_id, qs_after.first_token_id,
                    short_swap_top8_match ? 1 : 0, short_swap_gen_exact ? 1 : 0);

        // 1. Build Present Context (~3000 tokens)
        int p1_pos_tok = 0, p2_pos_tok = 0;
        const std::string present_text = build_present_context(engine, 3000, p1_pos_tok, p2_pos_tok);
        std::vector<size_t> pc0, pc1;
        auto present_tokens = engine.tokenize_with_offsets(present_text, false, true, pc0, pc1);
        const double present_mat_ms = engine.reset_session_kv(present_tokens);
        std::printf("  Present Context: tokens=%zu (P1@%d outside SWA, P2@%d inside SWA) mat=%.1f ms\n",
                    present_tokens.size(), p1_pos_tok, p2_pos_tok, present_mat_ms);

        // 2. Baseline SWA reference query BEFORE Swap Out + Check 1 repeatability
        auto qr_before = engine.query(q_ref_toks, 48, stops);
        auto qr_repeat = engine.query(q_ref_toks, 48, stops);
        const double baseline_repeat_max_logit_diff = std::fabs(static_cast<double>(qr_repeat.first_token_logit) - static_cast<double>(qr_before.first_token_logit));
        const bool baseline_repeat_top8_match = (qr_repeat.top8_checksum == qr_before.top8_checksum);
        const std::string clean_before = trim(strip_thought_tags(qr_before.raw_output));
        std::printf("  Q_ref BEFORE swap: top1=%d logit=%.6f hash=%016llx ttft=%.1fms dec=%.1ftok/s | repeat_diff=%.8f repeat_top8=%d | out=%s\n",
                    qr_before.first_token_id, qr_before.first_token_logit,
                    static_cast<unsigned long long>(qr_before.top8_checksum),
                    qr_before.ttft_ms, compute_decode_tok_s(qr_before),
                    baseline_repeat_max_logit_diff, baseline_repeat_top8_match ? 1 : 0,
                    clean_before.c_str());

        // 3. Swap Out (Present Context -> RAM)
        auto present_snap = engine.save_session_kv_state();
        const double present_kv_mib = static_cast<double>(present_snap.state_bytes.size()) / (1024.0 * 1024.0);
        std::printf("  Swap Out (Present -> RAM): %.2f MiB (%zu bytes) in %.2f ms\n",
                    present_kv_mib, present_snap.state_bytes.size(), present_snap.elapsed_ms);

        // 4. Cartridge Load & Filtering Query (Path A: llama_state_seq_set_data vs Path B: token remat)
        std::string filter_prompt = "\n\nExtract the exact requested values for these three entries from the archive as concise bullet points:\n";
        for (size_t i = 0; i < swap_facts.size(); ++i) {
            filter_prompt += "- " + swap_facts[i].entity + " (" + swap_facts[i].category + ")\n";
        }
        filter_prompt += "<turn|>\n<|turn>model\n";
        auto filter_toks = engine.tokenize_with_offsets(filter_prompt, false, true, qc0, qc1);

        auto eval_cart_swap = [&](const std::string & label, const PackedCartridge & cart, std::string & out_summary, int & out_matched, json & out_j) {
            // Pre-capture snapshot (simulating cartridge KV pre-saved in RAM)
            const double prep_mat_ms = engine.reset_session_kv(cart.tokens);
            auto cart_snap = engine.save_session_kv_state();
            const double cart_kv_mib = static_cast<double>(cart_snap.state_bytes.size()) / (1024.0 * 1024.0);

            // Path A: restore KV state from RAM
            const double path_a_load_ms = engine.restore_session_kv_state(cart_snap);
            auto qr_filt_a = engine.query(filter_toks, 128, stops);
            const std::string sum_a = trim(strip_thought_tags(qr_filt_a.raw_output));

            int matched_a = 0;
            for (const auto & f : swap_facts) {
                if (to_lower(sum_a).find(to_lower(f.expected)) != std::string::npos) ++matched_a;
            }

            // Path B: direct token rematerialization from ColdSpanPool
            const double path_b_remat_ms = engine.reset_session_kv(cart.tokens);
            auto qr_filt_b = engine.query(filter_toks, 128, stops);
            const std::string sum_b = trim(strip_thought_tags(qr_filt_b.raw_output));
            int matched_b = 0;
            for (const auto & f : swap_facts) {
                if (to_lower(sum_b).find(to_lower(f.expected)) != std::string::npos) ++matched_b;
            }

            std::printf("  Cartridge %s (%zu tok, %.2f MiB KV): save=%.2f ms | PathA set_data=%.2f ms (filter=%.1f ms, %d/3) | PathB remat=%.2f ms (filter=%.1f ms, %d/3)\n",
                        label.c_str(), cart.tokens.size(), cart_kv_mib, cart_snap.elapsed_ms,
                        path_a_load_ms, qr_filt_a.query_ms, matched_a,
                        path_b_remat_ms, qr_filt_b.query_ms, matched_b);

            out_summary = sum_a;
            out_matched = matched_a;
            out_j = {
                {"label", label},
                {"cartridge_tokens", static_cast<int>(cart.tokens.size())},
                {"retained_spans", cart.retained_spans},
                {"kv_bytes", cart_snap.state_bytes.size()},
                {"kv_mib", cart_kv_mib},
                {"kv_save_ms", cart_snap.elapsed_ms},
                {"prep_materialize_ms", prep_mat_ms},
                {"path_a_state_load_ms", path_a_load_ms},
                {"path_a_filter_query_ms", qr_filt_a.query_ms},
                {"path_a_filter_ttft_ms", qr_filt_a.ttft_ms},
                {"path_a_filter_decode_tok_per_s", compute_decode_tok_s(qr_filt_a)},
                {"path_a_extracted_matched", matched_a},
                {"path_a_summary", sum_a},
                {"path_b_remat_ms", path_b_remat_ms},
                {"path_b_filter_query_ms", qr_filt_b.query_ms},
                {"path_b_filter_ttft_ms", qr_filt_b.ttft_ms},
                {"path_b_filter_decode_tok_per_s", compute_decode_tok_s(qr_filt_b)},
                {"path_b_extracted_matched", matched_b},
                {"path_b_summary_matches_path_a", sum_b == sum_a}
            };
        };

        std::string sum_2k, sum_4k;
        int match_2k = 0, match_4k = 0;
        json j_cart_2k, j_cart_4k;
        eval_cart_swap("2K", chosen_pair->cart_2k, sum_2k, match_2k, j_cart_2k);
        eval_cart_swap("4K", chosen_pair->cart_4k, sum_4k, match_4k, j_cart_4k);

        const std::string chosen_summary = (match_4k >= match_2k) ? sum_4k : sum_2k;
        const std::string chosen_label = (match_4k >= match_2k) ? "4K" : "2K";

        // 5. Swap In (RAM -> Present Context)
        const double swap_in_ms = engine.restore_session_kv_state(present_snap);
        std::printf("  Swap In (RAM -> Present): %.2f ms\n", swap_in_ms);

        // 6. SWA Invariance Validation immediately after Swap In (BEFORE injection)
        auto qr_after = engine.query(q_ref_toks, 48, stops);
        const std::string clean_after = trim(strip_thought_tags(qr_after.raw_output));
        const double max_logit_diff = std::fabs(static_cast<double>(qr_after.first_token_logit) - static_cast<double>(qr_before.first_token_logit));
        const bool top1_match = (qr_after.first_token_id == qr_before.first_token_id);
        const bool top8_match = (qr_after.top8_checksum == qr_before.top8_checksum);
        const bool gen_exact_match = (qr_after.generated_tokens == qr_before.generated_tokens);
        const bool swa_pass = (top1_match && top8_match && gen_exact_match && max_logit_diff == 0.0);

        std::printf("  Q_ref AFTER  swap: top1=%d logit=%.6f hash=%016llx max_logit_diff=%.8f top1=%d top8=%d gen_exact=%d SWA=%s\n",
                    qr_after.first_token_id, qr_after.first_token_logit,
                    static_cast<unsigned long long>(qr_after.top8_checksum),
                    max_logit_diff, top1_match ? 1 : 0, top8_match ? 1 : 0,
                    gen_exact_match ? 1 : 0, swa_pass ? "PASS" : "FAIL");

        // 7. Injection + 2 Final Queries
        const std::string inject_text = "\n[Cartridge Retrieval Summary]\n" + chosen_summary + "\n";
        auto inject_tokens = engine.tokenize_with_offsets(inject_text, false, true, qc0, qc1);
        const double inject_append_ms = engine.append_session_kv(inject_tokens);
        const int active_after_inject = engine.active_kv_tokens();
        std::printf("  Injected %zu tokens in %.2f ms (active KV=%d)\n",
                    inject_tokens.size(), inject_append_ms, active_after_inject);

        const std::string q_final_present =
            "\n\nFrom our earlier active session context, what are the deployment codename, local telemetry server port, and alert channel?<turn|>\n<|turn>model\n";
        auto qfp_toks = engine.tokenize_with_offsets(q_final_present, false, true, qc0, qc1);
        auto qr_fp = engine.query(qfp_toks, 96, stops);
        const std::string clean_fp = trim(strip_thought_tags(qr_fp.raw_output));
        const std::string low_fp = to_lower(clean_fp);
        const bool hit_codename = low_fp.find("projeto-solsticio-77") != std::string::npos;
        const bool hit_port = low_fp.find("8742") != std::string::npos;
        const bool hit_chan = low_fp.find("#ops-aurora") != std::string::npos;
        const int fp_matched = (hit_codename ? 1 : 0) + (hit_port ? 1 : 0) + (hit_chan ? 1 : 0);

        std::string q_final_cart = "\n\nFrom the injected Cartridge Retrieval Summary, list the exact values for:\n";
        for (const auto & f : swap_facts) {
            q_final_cart += "- " + f.entity + "\n";
        }
        q_final_cart += "<turn|>\n<|turn>model\n";
        auto qfc_toks = engine.tokenize_with_offsets(q_final_cart, false, true, qc0, qc1);
        auto qr_fc = engine.query(qfc_toks, 96, stops);
        const std::string clean_fc = trim(strip_thought_tags(qr_fc.raw_output));
        const std::string low_fc = to_lower(clean_fc);
        int fc_matched = 0;
        for (const auto & f : swap_facts) {
            if (low_fc.find(to_lower(f.expected)) != std::string::npos) ++fc_matched;
        }

        std::printf("  Final Q1 (Present Context): %d/3 | codename=%d port=%d channel=%d | out=%s\n",
                    fp_matched, hit_codename ? 1 : 0, hit_port ? 1 : 0, hit_chan ? 1 : 0, clean_fp.c_str());
        std::printf("  Final Q2 (Injected %s Cart): %d/3 | out=%s\n",
                    chosen_label.c_str(), fc_matched, clean_fc.c_str());

        auto roundtrip = [&](const json & jc, bool path_a) -> double {
            const double load_ms = path_a ? jc["path_a_state_load_ms"].get<double>() : jc["path_b_remat_ms"].get<double>();
            const double filt_ms = path_a ? jc["path_a_filter_query_ms"].get<double>() : jc["path_b_filter_query_ms"].get<double>();
            return present_snap.elapsed_ms + load_ms + filt_ms + swap_in_ms + inject_append_ms;
        };

        receipt["phase2_context_swap"] = {
            {"cartridge_source", std::string("64K_x_") + std::to_string(chosen_pair->n_facts)},
            {"summary_injected_from", chosen_label},
            {"present_context", {
                {"tokens", static_cast<int>(present_tokens.size())},
                {"p1_pos_tok_outside_swa", p1_pos_tok},
                {"p2_pos_tok_inside_swa", p2_pos_tok},
                {"materialize_ms", present_mat_ms},
                {"kv_bytes", present_snap.state_bytes.size()},
                {"kv_mib", present_kv_mib},
                {"swap_out_ms", present_snap.elapsed_ms},
                {"swap_in_ms", swap_in_ms}
            }},
            {"target_cartridge_facts", [&]() {
                json arr = json::array();
                for (const auto & f : swap_facts) {
                    arr.push_back({{"id", f.id}, {"category", f.category}, {"entity", f.entity}, {"expected", f.expected}});
                }
                return arr;
            }()},
            {"cartridge_2k_swap", j_cart_2k},
            {"cartridge_4k_swap", j_cart_4k},
            {"swa_invariance", {
                {"before_top1_id", qr_before.first_token_id},
                {"before_top1_logit", qr_before.first_token_logit},
                {"before_top8_hash", static_cast<uint64_t>(qr_before.top8_checksum)},
                {"before_output", clean_before},
                {"baseline_repeat_max_logit_diff", baseline_repeat_max_logit_diff},
                {"baseline_repeat_top8_match", baseline_repeat_top8_match},
                {"short_context_tokens", static_cast<int>(short_tokens.size())},
                {"short_context_kv_mib", static_cast<double>(short_snap.state_bytes.size()) / (1024.0 * 1024.0)},
                {"short_swap_max_logit_diff", short_swap_max_logit_diff},
                {"short_swap_top8_match", short_swap_top8_match},
                {"short_swap_gen_exact", short_swap_gen_exact},
                {"after_top1_id", qr_after.first_token_id},
                {"after_top1_logit", qr_after.first_token_logit},
                {"after_top8_hash", static_cast<uint64_t>(qr_after.top8_checksum)},
                {"after_output", clean_after},
                {"max_logit_diff", max_logit_diff},
                {"top1_match", top1_match},
                {"top8_checksum_match", top8_match},
                {"generated_tokens_exact_match", gen_exact_match},
                {"pass", swa_pass}
            }},
            {"injection_and_final_queries", {
                {"inject_tokens", static_cast<int>(inject_tokens.size())},
                {"inject_append_ms", inject_append_ms},
                {"active_kv_tokens_after", active_after_inject},
                {"final_q1_present_matched", fp_matched},
                {"final_q1_present_total", 3},
                {"final_q1_hit_codename", hit_codename},
                {"final_q1_hit_port", hit_port},
                {"final_q1_hit_channel", hit_chan},
                {"final_q1_output", clean_fp},
                {"final_q1_ttft_ms", qr_fp.ttft_ms},
                {"final_q1_decode_tok_per_s", compute_decode_tok_s(qr_fp)},
                {"final_q2_cartridge_matched", fc_matched},
                {"final_q2_cartridge_total", 3},
                {"final_q2_output", clean_fc},
                {"final_q2_ttft_ms", qr_fc.ttft_ms},
                {"final_q2_decode_tok_per_s", compute_decode_tok_s(qr_fc)}
            }},
            {"roundtrip_total_ms", {
                {"cart_2k_path_a_state_seq", roundtrip(j_cart_2k, true)},
                {"cart_2k_path_b_remat", roundtrip(j_cart_2k, false)},
                {"cart_4k_path_a_state_seq", roundtrip(j_cart_4k, true)},
                {"cart_4k_path_b_remat", roundtrip(j_cart_4k, false)}
            }}
        };

        std::printf("\nRound-trip Swap Totals (swap_out + load/remat + filter + swap_in + inject):\n");
        std::printf("  2K Path A (state_seq): %.1f ms | Path B (remat): %.1f ms\n",
                    roundtrip(j_cart_2k, true), roundtrip(j_cart_2k, false));
        std::printf("  4K Path A (state_seq): %.1f ms | Path B (remat): %.1f ms\n",
                    roundtrip(j_cart_4k, true), roundtrip(j_cart_4k, false));

        if (!output_path.empty()) {
            std::filesystem::path p(output_path);
            if (p.has_parent_path()) {
                std::filesystem::create_directories(p.parent_path());
            }
            std::ofstream ofs(output_path);
            if (!ofs) throw std::runtime_error("Failed to open output JSON: " + output_path);
            ofs << receipt.dump(2) << "\n";
            std::printf("\nWrote receipt to %s\n", output_path.c_str());
        }
        return swa_pass ? 0 : 1;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "[cls-v2-cartridge-study] FATAL: %s\n", ex.what());
        return 1;
    }
}
