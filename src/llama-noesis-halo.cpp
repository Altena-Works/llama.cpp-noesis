// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 Altena Works
// llama-noesis-halo.cpp — Native C++17 Strict Total-O(1) Pyramid KV + Adaptive Per-Turn TBCR
// Zero-allocation-after-init implementation of SPEC-O1-TOTAL-V2 + Anti-Benchmaxing Adaptive TBCR.

#include "llama-noesis-halo.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int32_t kTextCapPerBlock = 192; // Fixed pre-allocated UTF-8 text slot per block (0 B growth!)
constexpr int32_t kMaxTierDMeta    = 8;

static inline uint64_t splitmix64_finalize(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return x == 0 ? 1ULL : x;
}

static uint64_t hash_u64_bytes(const char * data, size_t len, uint64_t salt = 0x9E3779B97F4A7C15ULL) {
    uint64_t h = 0xCBF29CE484222325ULL ^ salt;
    for (size_t i = 0; i < len; ++i) {
        h = (h ^ static_cast<uint8_t>(data[i])) * 0x100000001B3ULL;
    }
    return splitmix64_finalize(h);
}

static uint64_t hash_str_key(const std::string & s, uint64_t ns = 2) {
    return hash_u64_bytes(s.data(), s.size(), 0x517CC1B727220A95ULL ^ (ns * 0x9E3779B97F4A7C15ULL));
}

static uint64_t hash_tok_key(int32_t tok_id) {
    uint64_t x = (static_cast<uint64_t>(static_cast<uint32_t>(tok_id)) + 0x9E3779B97F4A7C15ULL);
    return splitmix64_finalize(x);
}

static std::string to_lower_ascii(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

static bool is_stop_cap(const std::string & w) {
    static const std::unordered_set<std::string> kStop = {
        "I", "I'm", "I've", "I'd", "I'll", "The", "This", "That", "These", "Those",
        "They", "He", "She", "It", "We", "You", "There", "Here",
        "Question", "Answer", "What", "Who", "Where", "When", "Why", "How",
        "Which", "User", "Assistant", "System", "Session", "During", "After", "Before", "While",
        "However", "Also", "Yes", "No", "In", "On", "At", "For", "From", "With",
        "By", "To", "Of", "An", "As", "But", "Or", "And", "Not"
    };
    return kStop.count(w) > 0;
}

static bool is_month_word(const std::string & wl) {
    static const std::unordered_set<std::string> kMonths = {
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
        "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"
    };
    return kMonths.count(wl) > 0;
}

static bool is_weekday_word(const std::string & wl) {
    static const std::unordered_set<std::string> kWeekdays = {
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun"
    };
    return kWeekdays.count(wl) > 0;
}

static std::string light_stem(const std::string & t) {
    if (t.size() <= 3) return t;
    if (t.size() > 4 && t.compare(t.size() - 3, 3, "ies") == 0) {
        return t.substr(0, t.size() - 3) + "y";
    }
    if (t.size() > 5 && t.compare(t.size() - 3, 3, "ing") == 0) {
        std::string b = t.substr(0, t.size() - 3);
        if (b.size() >= 2 && b[b.size() - 1] == b[b.size() - 2]) b.pop_back();
        return b;
    }
    if (t.size() > 4 && t.compare(t.size() - 2, 2, "ed") == 0 &&
        !(t.size() >= 3 && t.compare(t.size() - 3, 3, "eed") == 0)) {
        std::string b = t.substr(0, t.size() - 2);
        if (b.size() >= 2 && b[b.size() - 1] == b[b.size() - 2]) b.pop_back();
        return b;
    }
    if (t.size() > 3 && t.back() == 's' &&
        t[t.size() - 2] != 's' && t[t.size() - 2] != 'u' && t[t.size() - 2] != 'i') {
        return t.substr(0, t.size() - 1);
    }
    return t;
}

static bool is_year_word(const std::string & wl) {
    if (wl.size() != 4 && !(wl.size() == 5 && wl[4] == 's')) return false;
    if (!(wl[0] == '1' && wl[1] == '9') && !(wl[0] == '2' && wl[1] == '0')) return false;
    return std::isdigit(static_cast<unsigned char>(wl[2])) && std::isdigit(static_cast<unsigned char>(wl[3]));
}

static bool is_common_lower_stop(const std::string & wl) {
    static const std::unordered_set<std::string> kCommon = {
        "the", "a", "an", "of", "to", "in", "on", "at", "for", "by", "with", "from", "as",
        "is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "having",
        "do", "does", "did", "doing", "will", "would", "can", "could", "should", "may", "might",
        "that", "this", "these", "those", "it", "its", "and", "or", "but", "not", "no", "if",
        "then", "into", "over", "under", "about", "after", "again", "also", "back", "before",
        "between", "during", "earlier", "here", "just", "more", "most", "much", "only", "other",
        "our", "my", "your", "their", "them", "they", "out", "please", "really", "same", "some",
        "still", "sure", "than", "there", "through", "very", "well", "while",
        "what", "who", "where", "when", "which", "how", "why", "question", "answer",
        "going", "previous", "conversation", "chat", "wondering", "wonder", "remember",
        "recall", "mention", "mentioned", "discuss", "discussed", "talking", "asked",
        "checking", "check", "looking", "thinking", "think", "trying", "want", "wanted",
        "tell", "told", "know", "said", "give", "gives", "given", "make", "thing",
        // Closed-class 3-letter English stopwords (Carbon MAJOR-4)
        "his", "her", "him", "she", "any", "all", "one", "two", "get", "got", "put", "set",
        "let", "use", "try", "see", "saw", "say", "yes", "yet", "too", "far", "few", "own",
        "per", "via", "etc", "day", "way", "now", "new"
    };
    return kCommon.count(wl) > 0;
}

static bool is_pure_digits(const std::string & s) {
    if (s.empty()) return false;
    for (char c : s) if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    return true;
}

struct IdentEntry {
    std::string raw;
    std::string norm;
    float spec;
};

static bool is_number_unit_token(const std::string & w) {
    size_t i = 0;
    if (w.empty() || !std::isdigit(static_cast<unsigned char>(w[0]))) return false;
    while (i < w.size() && std::isdigit(static_cast<unsigned char>(w[i]))) ++i;
    if (i < w.size() && w[i] == '.') {
        ++i;
        size_t d0 = i;
        while (i < w.size() && std::isdigit(static_cast<unsigned char>(w[i]))) ++i;
        if (i == d0) return false;
    }
    size_t a0 = i;
    while (i < w.size() && std::isalpha(static_cast<unsigned char>(w[i]))) ++i;
    size_t alen = i - a0;
    return (i == w.size()) && (alen >= 1 && alen <= 6);
}

static bool is_digit_leading_hyphen_alpha(const std::string & w) {
    size_t dash = w.find('-');
    if (dash == std::string::npos || dash == 0) return false;
    size_t i = 0;
    while (i < dash && std::isdigit(static_cast<unsigned char>(w[i]))) ++i;
    if (i == 0) return false;
    if (i < dash) {
        std::string suf = to_lower_ascii(w.substr(i, dash - i));
        if (suf != "st" && suf != "nd" && suf != "rd" && suf != "th") return false;
    }
    size_t p = dash + 1;
    if (p >= w.size()) return false;
    while (p < w.size()) {
        size_t nx = w.find('-', p);
        if (nx == std::string::npos) nx = w.size();
        if (nx == p) return false;
        for (size_t k = p; k < nx; ++k) {
            if (!std::isalpha(static_cast<unsigned char>(w[k]))) return false;
        }
        p = (nx < w.size()) ? nx + 1 : w.size();
    }
    return true;
}

static bool is_version_tag(const std::string & w) {
    if (w.size() < 2 || (w[0] != 'v' && w[0] != 'V')) return false;
    size_t i = 1;
    while (i < w.size() && std::isdigit(static_cast<unsigned char>(w[i]))) ++i;
    if (i == 1) return false;
    if (i == w.size()) return true;
    return (i + 1 == w.size()) && std::isalpha(static_cast<unsigned char>(w[i]));
}

static float identifier_specificity(const std::string & w) {
    if (w.empty()) return 0.0f;
    std::string wl = to_lower_ascii(w);
    if (is_month_word(wl) || is_weekday_word(wl) || is_year_word(wl)) return 0.55f;
    if (is_number_unit_token(w)) return 0.25f;
    if (is_digit_leading_hyphen_alpha(w)) return 0.30f;
    bool has_digit = false, has_alpha = false, all_upper = true, has_hyphen = false, has_camel = false;
    bool seen_lower = false;
    for (unsigned char c : w) {
        if (std::isdigit(c)) has_digit = true;
        if (std::isalpha(c)) {
            has_alpha = true;
            if (std::isupper(c)) {
                if (seen_lower) has_camel = true;
            } else {
                all_upper = false;
                seen_lower = true;
            }
        }
        if (c == '-') has_hyphen = true;
    }
    if (has_hyphen && !has_digit) {
        size_t dash = w.find('-');
        if (dash == 1 && w.find('-', 2) == std::string::npos &&
            std::isalpha(static_cast<unsigned char>(w[0])) && w.size() >= 3) {
            bool rest_alpha = true;
            for (size_t k = 2; k < w.size(); ++k) {
                if (!std::isalpha(static_cast<unsigned char>(w[k]))) { rest_alpha = false; break; }
            }
            if (rest_alpha) return 0.65f;
        }
        bool all_caps_segs = true;
        size_t p = 0;
        while (p < w.size()) {
            size_t nx = w.find('-', p);
            if (nx == std::string::npos) nx = w.size();
            if (nx - p < 2) { all_caps_segs = false; break; }
            for (size_t k = p; k < nx; ++k) {
                if (!std::isupper(static_cast<unsigned char>(w[k]))) { all_caps_segs = false; break; }
            }
            if (!all_caps_segs) break;
            p = (nx < w.size()) ? nx + 1 : w.size();
        }
        return all_caps_segs ? 1.15f : 1.00f;
    }
    if (has_hyphen && has_digit && has_alpha) return 2.00f;
    if (has_digit && has_alpha) {
        if (w.size() <= 3 || is_version_tag(w)) return 0.70f;
        return 1.25f;
    }
    if (has_camel && w.size() >= 5) return 1.30f;
    if (has_alpha && all_upper && w.size() >= 3) return 1.15f;
    if (is_pure_digits(w)) return w.size() >= 4 ? 0.40f : 0.15f;
    if (w.size() >= 4) return 1.00f;
    return 0.70f;
}

static std::vector<std::string> split_words_simple(const std::string & s) {
    std::vector<std::string> out;
    std::string cur;
    for (size_t i = 0; i < s.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (std::isalnum(c) || c == '-' || c == '\'' || c >= 0x80) {
            cur.push_back(static_cast<char>(c));
        } else {
            if (!cur.empty()) {
                while (!cur.empty() && (cur.front() == '-' || cur.front() == '\'')) cur.erase(cur.begin());
                while (!cur.empty() && (cur.back() == '-' || cur.back() == '\'')) cur.pop_back();
                if (!cur.empty()) out.push_back(cur);
                cur.clear();
            }
        }
    }
    if (!cur.empty()) {
        while (!cur.empty() && (cur.front() == '-' || cur.front() == '\'')) cur.erase(cur.begin());
        while (!cur.empty() && (cur.back() == '-' || cur.back() == '\'')) cur.pop_back();
        if (!cur.empty()) out.push_back(cur);
    }
    return out;
}

static std::vector<IdentEntry> extract_identifiers(const std::string & text, bool skip_dates) {
    std::vector<IdentEntry> out;
    std::unordered_set<std::string> seen;
    // Split rough sentences on . ! ? \n :
    size_t start = 0;
    while (start < text.size()) {
        size_t end = text.find_first_of(".!?\n:", start);
        if (end == std::string::npos) end = text.size();
        std::string sent = text.substr(start, end - start);
        auto words = split_words_simple(sent);
        for (size_t wi = 0; wi < words.size(); ++wi) {
            const std::string & w = words[wi];
            if (is_stop_cap(w)) continue;
            bool has_digit = false, has_alpha = false, has_upper = false, has_camel = false, seen_lower = false;
            for (unsigned char c : w) {
                if (std::isdigit(c)) has_digit = true;
                if (std::isalpha(c)) {
                    has_alpha = true;
                    if (std::isupper(c)) {
                        has_upper = true;
                        if (seen_lower) has_camel = true;
                    } else {
                        seen_lower = true;
                    }
                }
            }
            bool has_code = (has_digit && has_alpha) || (has_camel && w.size() >= 5) || (wi > 0 && w.find('-') != std::string::npos && has_upper);
            bool has_long_num = is_pure_digits(w) && w.size() >= 4;
            bool is_mid_cap = (wi > 0) && w.size() >= 2 && std::isupper(static_cast<unsigned char>(w[0]));
            if (is_mid_cap || has_code || has_long_num) {
                std::string clean = w;
                if (clean.size() > 2 && clean.substr(clean.size() - 2) == "'s") clean.resize(clean.size() - 2);
                std::string cn = to_lower_ascii(clean);
                if (cn.empty() || is_common_lower_stop(cn)) continue;
                if (skip_dates && (is_month_word(cn) || is_weekday_word(cn) || is_year_word(cn))) continue;
                float sp = identifier_specificity(clean);
                if (skip_dates && sp <= 0.35f && !is_pure_digits(clean)) continue;
                if (seen.insert(cn).second) {
                    out.push_back({clean, cn, sp});
                }
            }
        }
        start = (end < text.size()) ? end + 1 : text.size();
    }
    return out;
}

static std::vector<std::string> extract_content_stems(
        const std::string & text,
        const std::unordered_set<std::string> & excl) {
    std::vector<std::string> out;
    std::unordered_set<std::string> seen;
    auto push_part = [&](const std::string & part) {
        std::string wn = to_lower_ascii(part);
        if (wn.size() < 3 || is_common_lower_stop(wn) || is_weekday_word(wn) ||
            is_month_word(wn) || is_year_word(wn) || is_pure_digits(wn) || excl.count(wn) > 0) {
            return;
        }
        std::string st = light_stem(wn);
        if (st.size() >= 3 && !is_common_lower_stop(st) && seen.insert(st).second) {
            out.push_back(st);
        }
    };
    auto words = split_words_simple(text);
    for (const auto & w : words) {
        push_part(w);
        if (w.find('-') != std::string::npos) {
            size_t p = 0;
            while (p < w.size()) {
                size_t nx = w.find('-', p);
                if (nx == std::string::npos) nx = w.size();
                if (nx > p) {
                    std::string seg = w.substr(p, nx - p);
                    bool all_a = true;
                    for (unsigned char c : seg) if (!std::isalpha(c)) { all_a = false; break; }
                    if (all_a) push_part(seg);
                }
                p = (nx < w.size()) ? nx + 1 : w.size();
            }
        }
        // RustXNG UTF-8 multi-byte (CJK) character bigrams (each 3-byte UTF-8 CJK char)
        std::vector<std::string> utf_chars;
        for (size_t i = 0; i < w.size(); ) {
            unsigned char b = static_cast<unsigned char>(w[i]);
            if (b >= 0xE0 && i + 2 < w.size()) {
                utf_chars.push_back(w.substr(i, 3));
                i += 3;
            } else if (b >= 0xC0 && i + 1 < w.size()) {
                i += 2;
            } else {
                ++i;
            }
        }
        if (utf_chars.size() >= 2) {
            for (size_t ci = 0; ci + 1 < utf_chars.size(); ++ci) {
                std::string bg = utf_chars[ci] + utf_chars[ci + 1];
                if (excl.count(bg) == 0 && seen.insert(bg).second) out.push_back(bg);
            }
        }
    }
    return out;
}

static bool has_revision_marker(const std::string & text) {
    std::string tl = to_lower_ascii(text);
    static const char * kMarkers[] = {
        "supersede", "replaced", "changed to", "updated to", "revised to",
        "reassigned to", "corrected to", "no longer", "instead of", "revoked",
        "cancelled", "deprecated", "switched", "dropped", "moved to", "shifted to"
    };
    for (const char * m : kMarkers) {
        if (tl.find(m) != std::string::npos) return true;
    }
    if (text.find("\xE5\x88\x87\xE3\x82\x8A\xE6\x9B\xBF\xE3\x81\x88") != std::string::npos) return true; // UTF-8 "切り替え"
    return false;
}

static bool has_user_directive_marker(const std::string & text) {
    if (text.empty()) return false;
    std::string tl = to_lower_ascii(text);
    static const char * kEnDir[] = {
        "important:", "must ", "never ", "always ", "do not ", "don't ",
        "rule:", "constraint:", "note:", "remember:", "key point", "correction:",
        "requirement:", "strictly ", "critical:", "warning:", "policy:",
        "specification:", "pinned:", "fix:", "actually,", "wrong,"
    };
    for (const char * m : kEnDir) {
        if (tl.find(m) != std::string::npos) return true;
    }
    static const char * kJaDir[] = {
        "\xE9\x87\x8D\xE8\xA6\x81",             // 重要
        "\xE5\xBF\x85\xE9\xA0\x88",             // 必須
        "\xE7\xA6\x81\xE6\xAD\xA2",             // 禁止
        "\xE7\xB5\xB6\xE5\xAF\xBE",             // 絶対
        "\xE3\x83\xAB\xE3\x83\xBC\xE3\x83\xAB", // ルール
        "\xE5\x88\xB6\xE7\xB4\x84",             // 制約
        "\xE5\x8E\xB3\xE5\xAE\x88",             // 厳守
        "\xE6\xB3\xA8\xE6\x84\x8F",             // 注意
        "\xE6\x8C\x87\xE6\x91\x98",             // 指摘
        "\xE8\xA8\x82\xE6\xAD\xA3",             // 訂正
        "\xE4\xBF\xAE\xE6\xAD\xA3",             // 修正
        "\xE8\xA6\x9A\xE3\x81\x88\xE3\x81\xA6", // 覚えて
        "\xE8\xA8\x98\xE6\x86\xB6",             // 記憶
        "\xE3\x83\x9D\xE3\x82\xA4\xE3\x83\xB3\xE3\x83\x88", // ポイント
        "\xE6\x96\xB9\xE9\x87\x9D",             // 方針
        "\xE4\xBB\x95\xE6\xA7\x98",             // 仕様
        "\xE5\x89\x8D\xE6\x8F\x90",             // 前提
        "\xE3\x83\x80\xE3\x83\xA1",             // ダメ
        "\xE3\x81\x97\xE3\x81\xAA\xE3\x81\x84\xE3\x81\xA7", // しないで
        "\xE3\x81\xA7\xE3\x81\xAF\xE3\x81\xAA\xE3\x81\x84", // ではない
        "\xE3\x81\xA7\xE3\x81\xAF\xE3\x81\xAA\xE3\x81\x8F", // ではなく
        "\xE9\x81\x95\xE3\x81\x86"              // 違う
    };
    for (const char * m : kJaDir) {
        if (text.find(m) != std::string::npos) return true;
    }
    return false;
}

static bool has_definition_marker(const std::string & text) {
    if (text.empty()) return false;
    std::string tl = to_lower_ascii(text);
    static const char * kEnDef[] = {
        "defined as", "refers to", "means ", "stands for", "terminology",
        "glossary", "definition:", "is called ", "aka "
    };
    for (const char * m : kEnDef) {
        if (tl.find(m) != std::string::npos) return true;
    }
    static const char * kJaDef[] = {
        "\xE3\x81\xA8\xE3\x81\xAF",             // とは
        "\xE5\xAE\x9A\xE7\xBE\xA9",             // 定義
        "\xE7\x94\xA8\xE8\xAA\x9E",             // 用語
        "\xE7\x95\xA5\xE7\xA7\xB0",             // 略称
        "\xE3\x82\x92\xE6\x8C\x87\xE3\x81\x99", // を指す
        "\xE3\x81\xAE\xE6\x84\x8F\xE5\x91\xB3"  // の意味
    };
    for (const char * m : kJaDef) {
        if (text.find(m) != std::string::npos) return true;
    }
    return false;
}

static bool has_code_syntax(const std::string & text) {
    if (text.empty()) return false;
    static const char * kCodeToks[] = {
        "```", "->", "::", "=>", "==", "!=", "<=", ">=", "&&", "||", "();",
        "def ", "fn ", "func ", "struct ", "class ", "enum ", "impl ", "const ",
        "return ", "import ", "#include", "async ", "await "
    };
    for (const char * m : kCodeToks) {
        if (text.find(m) != std::string::npos) return true;
    }
    int32_t brace_semi = 0;
    for (unsigned char c : text) {
        if (c == '{' || c == '}' || c == ';' || c == '[' || c == ']') {
            if (++brace_semi >= 2) return true;
        }
    }
    return false;
}

static bool has_casual_chatter_marker(const std::string & text) {
    if (text.empty() || has_code_syntax(text)) return false;
    std::string tl = to_lower_ascii(text);
    int32_t strong_hits = 0;
    int32_t ack_hits    = 0;
    static const char * kEnStrong[] = {
        "haha", "lol", "lmao", "good morning", "good evening", "goodbye",
        "see you", "chitchat", "how are you", "weather", "lunch", "coffee"
    };
    for (const char * m : kEnStrong) {
        if (tl.find(m) != std::string::npos) strong_hits++;
    }
    static const char * kJaStrong[] = {
        "\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF", // こんにちは
        "\xE3\x81\x8A\xE3\x81\xAF\xE3\x82\x88\xE3\x81\x86", // おはよう
        "\xE3\x81\x8A\xE7\x96\xB2\xE3\x82\x8C",             // お疲れ
        "\xE9\x9B\x91\xE8\xAB\x87",                         // 雑談
        "\xE5\xA4\xA9\xE6\xB0\x97",                         // 天気
        "\xE3\x81\x8A\xE6\x98\xBC",                         // お昼
        "\xE7\x9C\xA0\xE3\x81\x84",                         // 眠い
        "\xE3\x81\xB8\xE3\x81\x88",                         // へえ
        "\xE3\x81\xB5\xE3\x83\xBC\xE3\x82\x93"              // ふーん
    };
    for (const char * m : kJaStrong) {
        if (text.find(m) != std::string::npos) strong_hits++;
    }
    if (strong_hits > 0) return true;

    static const char * kEnAck[] = {
        "thank you", "thanks", "got it", "sounds good", "sure thing", "no problem",
        "alright", "okay ", "ok!", "ok.", "hey ", "hello ", "bye!", "bye.",
        "yep", "yeah", "yup", "cool!", "nice!"
    };
    for (const char * m : kEnAck) {
        if (tl.find(m) != std::string::npos) ack_hits++;
    }
    static const char * kJaAck[] = {
        "\xE4\xBA\x86\xE8\xA7\xA3",                         // 了解
        "\xE3\x81\x82\xE3\x82\x8A\xE3\x81\x8C\xE3\x81\xA8\xE3\x81\x86", // ありがとう
        "\xE3\x81\xAA\xE3\x82\x8B\xE3\x81\xBB\xE3\x81\xA9", // なるほど
        "\xE3\x81\x9D\xE3\x81\x86\xE3\x81\xA7\xE3\x81\x99\xE3\x81\xAD", // そうですね
        "\xE3\x82\x8F\xE3\x81\x8B\xE3\x82\x8A\xE3\x81\xBE\xE3\x81\x97\xE3\x81\x9F", // わかりました
        "\xE3\x82\x88\xE3\x82\x8D\xE3\x81\x97\xE3\x81\x8F"  // よろしく
    };
    for (const char * m : kJaAck) {
        if (text.find(m) != std::string::npos) ack_hits++;
    }
    // Only treat polite acknowledgements as pure casual chatter when short or stacked with other casual cues
    return (ack_hits >= 2) || (ack_hits >= 1 && text.size() <= 48);
}

static bool is_history_query(const std::string & text) {
    std::string tl = to_lower_ascii(text);
    static const char * kHist[] = {
        "previous", "original", "former", "older", "initial", "earlier", "prior", "before"
    };
    for (const char * h : kHist) {
        if (tl.find(h) != std::string::npos) return true;
    }
    static const char * kJaHist[] = {
        "\xE4\xBB\xA5\xE5\x89\x8D",         // 以前
        "\xE6\x9C\x80\xE5\x88\x9D",         // 最初
        "\xE5\x85\x83\xE3\x81\xAE",         // 元の
        "\xE5\xA4\x89\xE6\x9B\xB4\xE5\x89\x8D" // 変更前
    };
    for (const char * h : kJaHist) {
        if (text.find(h) != std::string::npos) return true;
    }
    return false;
}

static bool has_explicit_turn_ref(const std::string & text) {
    if (text.empty()) return false;
    auto words = split_words_simple(text);
    static const std::unordered_set<std::string> kEnRef = {
        "previous", "earlier", "above", "mentioned", "continue", "refactor", "modify", "extend"
    };
    for (const auto & w : words) {
        if (kEnRef.count(to_lower_ascii(w)) > 0) return true;
    }
    static const char * kJaRef[] = {
        "\xE3\x81\x95\xE3\x81\xA3\xE3\x81\x8D",             // さっき
        "\xE5\x85\x88\xE3\x81\xBB\xE3\x81\xA9",             // 先ほど
        "\xE3\x81\x95\xE3\x81\x8D\xE3\x81\xBB\xE3\x81\xA9", // さきほど
        "\xE7\x9B\xB4\xE5\x89\x8D",                         // 直前
        "\xE3\x82\xBF\xE3\x83\xBC\xE3\x83\xB3\xE5\x89\x8D", // ターン前
        "\xE5\x89\x8D\xE3\x82\xBF\xE3\x83\xBC\xE3\x83\xB3", // 前ターン
        "\xE5\x89\x8D\xE3\x81\xAE",                         // 前の
        "\xE5\x89\x8D\xE5\x9B\x9E",                         // 前回
        "\xE3\x81\x9D\xE3\x82\x8C",                         // それ
        "\xE3\x81\x93\xE3\x82\x8C",                         // これ
        "\xE3\x81\x9D\xE3\x81\xAE",                         // その
        "\xE3\x81\x93\xE3\x81\xAE",                         // この
        "\xE7\xB6\x9A\xE3\x81\x8D",                         // 続き
        "\xE7\xB6\x9A\xE3\x81\x91\xE3\x81\xA6",             // 続けて
        "\xE4\xB8\x8A\xE8\xA8\x98",                         // 上記
        "\xE5\x89\x8D\xE8\xBF\xB0",                         // 前述
        "\xE8\xA9\xB3\xE3\x81\x97\xE3\x81\x8F",             // 詳しく
        "\xE8\xA9\xB3\xE7\xB4\xB0",                         // 詳細
        "\xE4\xBF\xAE\xE6\xAD\xA3\xE3\x81\x97",             // 修正し
        "\xE8\xBF\xBD\xE5\x8A\xA0\xE3\x81\x97",             // 追加し
        "\xE5\xA4\x89\xE6\x9B\xB4\xE3\x81\x97",             // 変更し
        "\xE6\x9B\xB8\xE3\x81\x8D\xE6\x8F\x9B\xE3\x81\x88", // 書き換え
        "\xE3\x83\xAA\xE3\x83\x95\xE3\x82\xA1\xE3\x82\xAF\xE3\x82\xBF" // リファクタ
    };
    for (const char * m : kJaRef) {
        if (text.find(m) != std::string::npos) return true;
    }
    return false;
}

static bool has_anaphora_followup(const std::string & text) {
    if (has_explicit_turn_ref(text)) return true;
    auto words = split_words_simple(text);
    static const std::unordered_set<std::string> kAna = {
        "it", "its", "that", "those", "they", "them", "their", "he", "him", "his",
        "she", "her", "hers", "there", "same", "also", "again", "earlier", "before", "mentioned"
    };
    for (const auto & w : words) {
        if (kAna.count(to_lower_ascii(w)) > 0) return true;
    }
    return false;
}

static std::vector<std::pair<std::string, std::string>> extract_titled_pairs(const std::string & text) {
    std::vector<std::pair<std::string, std::string>> out;
    auto words = split_words_simple(text);
    for (size_t i = 0; i + 1 < words.size(); ++i) {
        const auto & a = words[i];
        const auto & b = words[i + 1];
        if (a.size() >= 3 && b.size() >= 3 &&
            std::isupper(static_cast<unsigned char>(a[0])) &&
            std::isupper(static_cast<unsigned char>(b[0])) &&
            !is_stop_cap(a) && !is_stop_cap(b)) {
            std::string an = to_lower_ascii(a), bn = to_lower_ascii(b);
            if (!is_common_lower_stop(an) && !is_common_lower_stop(bn) && !is_month_word(an) && !is_month_word(bn)) {
                out.emplace_back(an, bn);
            }
        }
    }
    return out;
}

static float identifier_match_ratio(const std::vector<IdentEntry> & q_ids, const std::string & doc_text) {
    if (q_ids.empty()) return 1.0f;
    std::string dl = to_lower_ascii(doc_text);
    auto dwords = split_words_simple(dl);
    std::unordered_set<std::string> dset(dwords.begin(), dwords.end());
    for (const auto & dw : dwords) {
        size_t pos = 0;
        while (pos < dw.size()) {
            size_t dash = dw.find('-', pos);
            std::string part = (dash == std::string::npos) ? dw.substr(pos) : dw.substr(pos, dash - pos);
            if (part.size() >= 2) dset.insert(part);
            if (dash == std::string::npos) break;
            pos = dash + 1;
        }
    }
    float hit_w = 0.0f, tot_w = 0.0f;
    for (const auto & qi : q_ids) {
        float w = std::max(0.25f, qi.spec);
        tot_w += w;
        if (dset.count(qi.norm) > 0 || (qi.norm.size() >= 4 && dl.find(qi.norm) != std::string::npos)) {
            hit_w += w;
        }
    }
    return hit_w / std::max(1e-6f, tot_w);
}

static void robust_z_scores(const float * vals, int32_t n, float * out) {
    if (n <= 1) {
        for (int32_t i = 0; i < n; ++i) out[i] = 0.0f;
        return;
    }
    std::vector<float> tmp(vals, vals + n);
    std::nth_element(tmp.begin(), tmp.begin() + n / 2, tmp.end());
    float med = tmp[n / 2];
    for (int32_t i = 0; i < n; ++i) tmp[i] = std::fabs(vals[i] - med);
    std::nth_element(tmp.begin(), tmp.begin() + n / 2, tmp.end());
    float mad = tmp[n / 2];
    float scale = 1.4826f * mad;
    if (scale <= 1e-6f) {
        double mean = 0.0;
        for (int32_t i = 0; i < n; ++i) mean += vals[i];
        mean /= static_cast<double>(n);
        double var = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            double d = vals[i] - mean;
            var += d * d;
        }
        scale = static_cast<float>(std::sqrt(var / static_cast<double>(n)));
    }
    if (scale <= 1e-6f) {
        for (int32_t i = 0; i < n; ++i) out[i] = 0.0f;
        return;
    }
    float inv = 1.0f / scale;
    for (int32_t i = 0; i < n; ++i) out[i] = (vals[i] - med) * inv;
}

// Exact FP64 + 2-term Cody-Waite 2*pi RoPE rotation (matches CUDA/CPU FP64 RoPE up to pos=2B+)
static void rotate_key_fp64(float * k, int32_t dh, int32_t rdim, const double * inv_freq_f64, int64_t delta_pos, bool interleaved) {
    if (!inv_freq_f64 || rdim <= 0 || delta_pos == 0) return;
    constexpr double INV_TWO_PI = 0.15915494309189533577;
    constexpr double TWO_PI_HI  = 6.28318530717958623200;
    constexpr double TWO_PI_LO  = 2.449293598294706414e-16;
    const int32_t half = rdim / 2;
    const double dpos = static_cast<double>(delta_pos);
    if (interleaved) {
        for (int32_t j = 0; j < half; ++j) {
            double theta = dpos * inv_freq_f64[j];
            double kw = std::rint(theta * INV_TWO_PI);
            double tr = std::fma(-kw, TWO_PI_HI, theta) - kw * TWO_PI_LO;
            double cs = std::cos(tr);
            double sn = std::sin(tr);
            double k0 = static_cast<double>(k[2 * j]);
            double k1 = static_cast<double>(k[2 * j + 1]);
            k[2 * j]     = static_cast<float>(k0 * cs - k1 * sn);
            k[2 * j + 1] = static_cast<float>(k1 * cs + k0 * sn);
        }
    } else {
        for (int32_t j = 0; j < half; ++j) {
            double theta = dpos * inv_freq_f64[j];
            double kw = std::rint(theta * INV_TWO_PI);
            double tr = std::fma(-kw, TWO_PI_HI, theta) - kw * TWO_PI_LO;
            double cs = std::cos(tr);
            double sn = std::sin(tr);
            double k0 = static_cast<double>(k[j]);
            double k1 = static_cast<double>(k[j + half]);
            k[j]        = static_cast<float>(k0 * cs - k1 * sn);
            k[j + half] = static_cast<float>(k1 * cs + k0 * sn);
        }
    }
    (void)dh;
}

// Strict O(1) Fixed 68 KiB W-TinyLFU Doorkeeper (32K-bit Bloom) + 4x16K Count-Min Sketch
struct TinyLFUSketch {
    static constexpr uint32_t kDkWords = 512;   // 32,768 bits = 4 KiB
    static constexpr uint32_t kCmsRows = 4;
    static constexpr uint32_t kCmsCols = 16384; // 64 KiB
    static constexpr uint32_t kCmsMask = kCmsCols - 1U;
    static constexpr uint32_t kDkMask  = (kDkWords * 64U) - 1U;

    std::vector<uint64_t> dk_bits;
    std::vector<uint8_t>  cms;

    void init() {
        dk_bits.assign(kDkWords, 0ULL);
        cms.assign(static_cast<size_t>(kCmsRows) * kCmsCols, static_cast<uint8_t>(0));
    }

    void reset() {
        std::fill(dk_bits.begin(), dk_bits.end(), 0ULL);
        std::fill(cms.begin(), cms.end(), static_cast<uint8_t>(0));
    }

    void reset_doorkeeper() {
        std::fill(dk_bits.begin(), dk_bits.end(), 0ULL);
    }

    void halve_cms() {
        for (uint8_t & c : cms) c = static_cast<uint8_t>(c >> 1);
    }

    size_t host_bytes() const {
        return dk_bits.capacity() * sizeof(uint64_t) + cms.capacity() * sizeof(uint8_t);
    }

    static inline uint32_t cms_col(uint64_t kh, uint32_t row) {
        uint64_t h = splitmix64_finalize(kh ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(row + 1U)));
        return static_cast<uint32_t>(h) & kCmsMask;
    }

    bool dk_test(uint64_t kh) const {
        uint32_t b1 = static_cast<uint32_t>(kh) & kDkMask;
        uint32_t b2 = static_cast<uint32_t>(kh >> 32) & kDkMask;
        return ((dk_bits[b1 >> 6] >> (b1 & 63U)) & 1ULL) != 0ULL &&
               ((dk_bits[b2 >> 6] >> (b2 & 63U)) & 1ULL) != 0ULL;
    }

    uint32_t estimate(uint64_t kh) const {
        if (kh == 0ULL || cms.empty()) return 0U;
        uint8_t mn = 255U;
        for (uint32_t r = 0; r < kCmsRows; ++r) {
            uint8_t v = cms[static_cast<size_t>(r) * kCmsCols + cms_col(kh, r)];
            if (v < mn) mn = v;
        }
        if (mn > 0U) return static_cast<uint32_t>(mn) + 1U;
        return dk_test(kh) ? 1U : 0U;
    }

    // Returns true if key passed Doorkeeper (seen >= 2 times), false if first-time probation.
    bool touch(uint64_t kh, uint32_t & out_est) {
        if (kh == 0ULL || cms.empty()) { out_est = 0U; return false; }
        uint32_t b1 = static_cast<uint32_t>(kh) & kDkMask;
        uint32_t b2 = static_cast<uint32_t>(kh >> 32) & kDkMask;
        uint64_t m1 = 1ULL << (b1 & 63U);
        uint64_t m2 = 1ULL << (b2 & 63U);
        bool in_dk = ((dk_bits[b1 >> 6] & m1) != 0ULL) && ((dk_bits[b2 >> 6] & m2) != 0ULL);
        dk_bits[b1 >> 6] |= m1;
        dk_bits[b2 >> 6] |= m2;
        uint8_t mn = 255U;
        for (uint32_t r = 0; r < kCmsRows; ++r) {
            uint8_t v = cms[static_cast<size_t>(r) * kCmsCols + cms_col(kh, r)];
            if (v < mn) mn = v;
        }
        if (in_dk || mn > 0U) {
            uint8_t new_mn = 255U;
            for (uint32_t r = 0; r < kCmsRows; ++r) {
                uint8_t & cell = cms[static_cast<size_t>(r) * kCmsCols + cms_col(kh, r)];
                if (cell < 255U) cell++;
                if (cell < new_mn) new_mn = cell;
            }
            out_est = static_cast<uint32_t>(new_mn) + 1U;
            return true;
        }
        out_est = 1U;
        return false;
    }
};

// 8-Way Set-Associative Fixed-Capacity Bounded Identifier Dictionary (ZERO dynamic growth!)
struct BoundedDict {
    static constexpr int32_t kWays = 8;
    int32_t n_sets = 2048;
    int32_t m_post = 8;
    double  n_eff_pages = 0.0;
    int64_t now_page = 0;
    float   decay_tau_pages = 256.0f;
    bool    enable_priority_decay = true;

    std::vector<uint64_t> key_hash;  // [n_sets * 8]
    std::vector<uint32_t> key_df;    // [n_sets * 8]
    std::vector<float>    key_spec;  // [n_sets * 8]
    std::vector<float>    key_prio;  // [n_sets * 8]
    std::vector<uint8_t>  key_pcls;  // [n_sets * 8] best priority class (0=P0,1=P1,2=P2,3=P3)
    std::vector<int64_t>  key_lpage; // [n_sets * 8] last page seen
    std::vector<int32_t>  post_blk;  // [n_sets * 8 * m_post]
    std::vector<uint32_t> post_gen;  // [n_sets * 8 * m_post]
    std::vector<uint8_t>  post_tf;   // [n_sets * 8 * m_post]
    std::vector<uint8_t>  post_st;   // [n_sets * 8 * m_post]

    // Fixed Tier-D metadata for O(1) revision matching
    int32_t n_d = 256;
    std::vector<uint64_t> tier_d_ents;  // [n_d * kMaxTierDMeta]
    std::vector<float>    tier_d_spec;  // [n_d]

    void init(int32_t max_keys, int32_t max_postings, int32_t n_dict_blocks) {
        n_sets = std::max(1, max_keys / kWays);
        m_post = std::max(1, max_postings);
        n_d = std::max(1, n_dict_blocks);
        size_t n_entries = static_cast<size_t>(n_sets) * kWays;
        key_hash.assign(n_entries, 0ULL);
        key_df.assign(n_entries, 0U);
        key_spec.assign(n_entries, 0.0f);
        key_prio.assign(n_entries, 0.0f);
        key_pcls.assign(n_entries, static_cast<uint8_t>(LLAMA_NOESIS_PRIO_P2_NORMAL));
        key_lpage.assign(n_entries, 0);
        post_blk.assign(n_entries * m_post, -1);
        post_gen.assign(n_entries * m_post, 0U);
        post_tf.assign(n_entries * m_post, 0U);
        post_st.assign(n_entries * m_post, 0U);
        tier_d_ents.assign(static_cast<size_t>(n_d) * kMaxTierDMeta, 0ULL);
        tier_d_spec.assign(static_cast<size_t>(n_d), 0.0f);
        n_eff_pages = 0.0;
        now_page = 0;
    }

    void reset() {
        std::fill(key_hash.begin(), key_hash.end(), 0ULL);
        std::fill(key_df.begin(), key_df.end(), 0U);
        std::fill(key_spec.begin(), key_spec.end(), 0.0f);
        std::fill(key_prio.begin(), key_prio.end(), 0.0f);
        std::fill(key_pcls.begin(), key_pcls.end(), static_cast<uint8_t>(LLAMA_NOESIS_PRIO_P2_NORMAL));
        std::fill(key_lpage.begin(), key_lpage.end(), 0);
        std::fill(post_blk.begin(), post_blk.end(), -1);
        std::fill(post_gen.begin(), post_gen.end(), 0U);
        std::fill(post_tf.begin(), post_tf.end(), static_cast<uint8_t>(0));
        std::fill(post_st.begin(), post_st.end(), static_cast<uint8_t>(0));
        std::fill(tier_d_ents.begin(), tier_d_ents.end(), 0ULL);
        std::fill(tier_d_spec.begin(), tier_d_spec.end(), 0.0f);
        n_eff_pages = 0.0;
        now_page = 0;
    }

    void halve_df() {
        for (size_t i = 0; i < key_df.size(); ++i) {
            if (key_hash[i] != 0ULL) {
                key_df[i] = std::max<uint32_t>(1U, key_df[i] >> 1);
            }
        }
    }

    size_t host_bytes() const {
        return key_hash.capacity() * sizeof(uint64_t)
             + key_df.capacity() * sizeof(uint32_t)
             + key_spec.capacity() * sizeof(float)
             + key_prio.capacity() * sizeof(float)
             + key_pcls.capacity() * sizeof(uint8_t)
             + key_lpage.capacity() * sizeof(int64_t)
             + post_blk.capacity() * sizeof(int32_t)
             + post_gen.capacity() * sizeof(uint32_t)
             + post_tf.capacity() * sizeof(uint8_t)
             + post_st.capacity() * sizeof(uint8_t)
             + tier_d_ents.capacity() * sizeof(uint64_t)
             + tier_d_spec.capacity() * sizeof(float);
    }

    uint32_t lookup_df(uint64_t kh) const {
        if (kh == 0) return 0;
        size_t base = static_cast<size_t>(kh % static_cast<uint64_t>(n_sets)) * kWays;
        for (int32_t w = 0; w < kWays; ++w) {
            if (key_hash[base + w] == kh) return key_df[base + w];
        }
        return 0;
    }

    void register_posting(
            uint64_t kh,
            int32_t blk_id,
            uint32_t blk_gen,
            const uint32_t * live_block_gen,
            uint8_t tf,
            float spec,
            uint8_t state,
            bool inc_df,
            uint8_t prio_cls = LLAMA_NOESIS_PRIO_P2_NORMAL,
            bool allow_evict_admit = true,
            uint32_t sketch_freq = 1U) {
        if (kh == 0) return;
        size_t base = static_cast<size_t>(kh % static_cast<uint64_t>(n_sets)) * kWays;
        const double n_eff = std::max(1.0, n_eff_pages);
        const double tau = std::max(1.0, static_cast<double>(decay_tau_pages));
        auto live_prio_fn = [&](float sp, uint32_t df, uint8_t pcls, int64_t lp, uint32_t sfreq) -> float {
            double dff = static_cast<double>(std::max(1U, df));
            double idf = std::log(1.0 + (n_eff + 2.0) / (dff + 0.5));
            if (!enable_priority_decay) {
                return static_cast<float>(sp * 2.0 + idf / std::pow(dff, 0.35));
            }
            // v2.5 ACT-R time-decayed & W-TinyLFU recurring-term dictionary priority:
            // P0 user terms & P1 recurring/code terms strongly outrank 1-off low-spec noise!
            double cls_bonus = (pcls == LLAMA_NOESIS_PRIO_P0_USER) ? 8.0
                             : ((pcls == LLAMA_NOESIS_PRIO_P1_TERM) ? 4.5
                                : ((pcls == LLAMA_NOESIS_PRIO_P3_CASUAL) ? -4.0 : 0.0));
            double beta = (pcls == LLAMA_NOESIS_PRIO_P0_USER) ? 0.02
                        : ((pcls == LLAMA_NOESIS_PRIO_P1_TERM) ? 0.07
                           : ((pcls == LLAMA_NOESIS_PRIO_P3_CASUAL) ? 0.45 : 0.20));
            double age = static_cast<double>(std::max<int64_t>(0, now_page - lp));
            double decay_pen = beta * std::log1p(age / tau);
            uint32_t eff_freq = std::max(df, sfreq);
            double freq_term = (eff_freq >= 2U)
                ? (1.10 * std::log1p(static_cast<double>(std::min<uint32_t>(eff_freq, 64U))))
                : ((sp >= 1.25f || pcls <= LLAMA_NOESIS_PRIO_P1_TERM) ? 0.85 : -1.50);
            // Penalize ubiquitous boilerplate (>25% of effective window)
            double ub_pen = (dff > 0.25 * n_eff && n_eff >= 32.0) ? 2.5 : 0.0;
            return static_cast<float>(cls_bonus + sp * 2.0 + 0.55 * idf + freq_term - decay_pen - ub_pen);
        };
        int32_t match_w = -1, empty_w = -1, evict_w = 0;
        float min_prio = std::numeric_limits<float>::infinity();
        for (int32_t w = 0; w < kWays; ++w) {
            size_t idx = base + w;
            if (key_hash[idx] == kh) { match_w = w; break; }
            if (key_hash[idx] == 0ULL && empty_w < 0) empty_w = w;
            if (key_hash[idx] != 0ULL) {
                float lp = live_prio_fn(key_spec[idx], key_df[idx], key_pcls[idx], key_lpage[idx], key_df[idx]);
                key_prio[idx] = lp;
                if (lp < min_prio) { min_prio = lp; evict_w = w; }
            }
        }
        size_t slot = 0;
        if (match_w >= 0) {
            slot = base + match_w;
            if (inc_df && key_df[slot] < 0x7FFFFFFFU) key_df[slot] += 1U;
            if (spec > key_spec[slot]) key_spec[slot] = spec;
            if (prio_cls < key_pcls[slot]) key_pcls[slot] = prio_cls;
            key_lpage[slot] = now_page;
        } else {
            if (empty_w < 0) {
                if (!allow_evict_admit) {
                    return; // W-TinyLFU Doorkeeper: reject unverified 1-off noise once set is full!
                }
                float new_prio = live_prio_fn(spec, inc_df ? 1U : 0U, prio_cls, now_page, sketch_freq);
                if (new_prio + 1e-4f < min_prio) {
                    return; // Priority admission control: never evict higher-value P0/P1/code keys!
                }
            }
            slot = base + (empty_w >= 0 ? empty_w : evict_w);
            key_hash[slot] = kh;
            key_df[slot] = inc_df ? 1U : 0U;
            key_spec[slot] = spec;
            key_pcls[slot] = prio_cls;
            key_lpage[slot] = now_page;
            size_t pbase = slot * m_post;
            for (int32_t j = 0; j < m_post; ++j) {
                post_blk[pbase + j] = -1;
                post_gen[pbase + j] = 0U;
                post_tf[pbase + j]  = 0U;
                post_st[pbase + j]  = 0U;
            }
        }
        key_prio[slot] = live_prio_fn(key_spec[slot], key_df[slot], key_pcls[slot], key_lpage[slot], sketch_freq);

        size_t pbase = slot * m_post;
        int32_t dst_j = -1;
        // Reuse existing matching blk, empty slot, stale slot, revoked, or oldest slot (FIFO)
        for (int32_t j = 0; j < m_post; ++j) {
            int32_t pb = post_blk[pbase + j];
            if (pb == blk_id && post_gen[pbase + j] == blk_gen) { dst_j = j; break; }
            if (pb < 0 && dst_j < 0) dst_j = j;
        }
        if (dst_j < 0) {
            for (int32_t j = 0; j < m_post; ++j) {
                int32_t pb = post_blk[pbase + j];
                if (pb < 0 || post_gen[pbase + j] != live_block_gen[pb] || post_st[pbase + j] == LLAMA_NOESIS_STATE_REVOKED) {
                    dst_j = j;
                    break;
                }
            }
        }
        if (dst_j < 0) {
            // Shift left to evict oldest posting (O(M_post=8))
            for (int32_t j = 0; j + 1 < m_post; ++j) {
                post_blk[pbase + j] = post_blk[pbase + j + 1];
                post_gen[pbase + j] = post_gen[pbase + j + 1];
                post_tf[pbase + j]  = post_tf[pbase + j + 1];
                post_st[pbase + j]  = post_st[pbase + j + 1];
            }
            dst_j = m_post - 1;
        }
        post_blk[pbase + dst_j] = blk_id;
        post_gen[pbase + dst_j] = blk_gen;
        post_tf[pbase + dst_j]  = tf;
        post_st[pbase + dst_j]  = state;
    }

    struct Posting {
        int32_t blk;
        uint8_t tf;
        uint8_t st;
    };

    uint32_t query_postings(
            uint64_t kh,
            const uint32_t * live_block_gen,
            const uint8_t * live_block_state,
            std::vector<Posting> & out) const {
        out.clear();
        if (kh == 0) return 0;
        size_t base = static_cast<size_t>(kh % static_cast<uint64_t>(n_sets)) * kWays;
        for (int32_t w = 0; w < kWays; ++w) {
            size_t slot = base + w;
            if (key_hash[slot] != kh) continue;
            size_t pbase = slot * m_post;
            for (int32_t j = 0; j < m_post; ++j) {
                int32_t pb = post_blk[pbase + j];
                if (pb < 0) continue;
                if (post_gen[pbase + j] != live_block_gen[pb]) continue; // O(1) stale check!
                uint8_t lst = live_block_state[pb];
                if (lst == LLAMA_NOESIS_STATE_REVOKED) continue;
                out.push_back({pb, post_tf[pbase + j], lst});
            }
            return key_df[slot];
        }
        return 0;
    }
};

} // namespace

struct llama_noesis_halo_ctx {
    llama_noesis_halo_config cfg;
    int32_t L_g = 1;
    int32_t Hkv = 1;
    int32_t Dh  = 64;
    int32_t D   = 256;
    int32_t P   = 16;

    int32_t n_r = 256, n_m = 512, n_l = 1024, n_xl = 512, n_d = 256, n_tot = 2560;
    int32_t r_off = 0, m_off = 256, l_off = 768, xl_off = 1792, d_off = 2304;
    int32_t n_d_p0 = 128, n_d_p1 = 128;

    std::vector<float>  inv_freq;
    std::vector<double> inv_freq_f64;
    double  rope_freq_base = 0.0;
    int32_t rotary_dim = 0;

    // Pre-allocated Host Pyramid Zero-Cancellation Asymmetric INT8 KV (Carbon CRITICAL-1)
    std::vector<int8_t> k_q;  // [L_g, Hkv, n_tot, P, Dh]
    std::vector<float>  k_s;  // [L_g, Hkv, n_tot, Dh]
    std::vector<float>  k_zp; // [L_g, Hkv, n_tot, Dh]
    std::vector<int8_t> v_q;  // [L_g, Hkv, n_tot, P, Dh]
    std::vector<float>  v_s;  // [L_g, Hkv, n_tot, P]
    std::vector<float>  v_zp; // [L_g, Hkv, n_tot, P]

    // Fixed Quest min/max envelopes: [L_g, Hkv, n_tot, Dh]
    std::vector<float> p_kmin;
    std::vector<float> p_kmax;

    // Fixed semantic centroids: [n_tot, D]
    std::vector<float> sem_iso;
    std::vector<float> sem_ctx;

    // Per-slot metadata: [n_tot, P]
    std::vector<int64_t> slot_pos;
    std::vector<int32_t> slot_mult;
    std::vector<float>   slot_log_m;
    std::vector<float>   slot_sal;
    std::vector<int32_t> slot_tok;

    // Per-block metadata: [n_tot]
    std::vector<uint8_t>  block_valid;
    std::vector<uint8_t>  block_tier;
    std::vector<uint8_t>  block_state;
    std::vector<uint8_t>  block_prio;
    std::vector<uint32_t> block_gen;
    std::vector<float>    block_sal;
    std::vector<uint32_t> block_hits;
    std::vector<float>    block_hits_dec;
    std::vector<int64_t>  block_last_hit_page;
    std::vector<int64_t>  block_span0;
    std::vector<int64_t>  block_span1;
    std::vector<int64_t>  block_orig_page;
    std::vector<int64_t>  block_orig_page_end;
    std::vector<float>    block_log_m_max;
    std::vector<char>     block_text; // [n_tot * kTextCapPerBlock] fixed UTF-8 buffer!

    // Chunk-invariant fixed staging buffers
    std::vector<float>   stage_r_k; // [L_g, Hkv, P, Dh]
    std::vector<float>   stage_r_v; // [L_g, Hkv, P, Dh]
    std::vector<float>   stage_r_h; // [P, D]
    std::vector<float>   stage_r_hnorm;
    std::vector<float>   stage_r_knorm;
    std::vector<int64_t> stage_r_pos;
    std::vector<int32_t> stage_r_tok;
    char                 stage_r_text[kTextCapPerBlock];
    int32_t              stage_r_len = 0;
    uint8_t              stage_r_prio_hint = LLAMA_NOESIS_PRIO_AUTO;

    // 4-slot staging for R->M, M->L, and L->XL coarsening (fixed pre-allocated)
    struct StageBlock {
        std::vector<float>   k; // [L_g, Hkv, P, Dh]
        std::vector<float>   v; // [L_g, Hkv, P, Dh]
        std::vector<float>   sem; // [D]
        std::vector<int64_t> pos; // [P]
        std::vector<int32_t> mult; // [P]
        std::vector<float>   sal; // [P]
        std::vector<int32_t> tok; // [P]
        int64_t orig_p0 = -1, orig_p1 = -1;
        uint8_t state = LLAMA_NOESIS_STATE_ACTIVE;
        uint8_t prio  = LLAMA_NOESIS_PRIO_P2_NORMAL;
        char    text[kTextCapPerBlock];
    };
    StageBlock stage_m[4];
    StageBlock stage_l[4];
    StageBlock stage_xl[4];
    int32_t stage_m_len = 0;
    int32_t stage_l_len = 0;
    int32_t stage_xl_len = 0;

    // Ring pointers & counters
    int32_t r_ptr = 0, r_cnt = 0, last_r_blk = -1;
    int32_t m_ptr = 0, m_cnt = 0, last_m_blk = -1;
    int32_t l_ptr = 0, l_cnt = 0, last_l_blk = -1;
    int32_t xl_cnt = 0, d_cnt = 0, d_p0_cnt = 0, d_p1_cnt = 0;
    int64_t committed_evicted_tokens = 0;
    int64_t sealed_pages_total = 0;
    int64_t p0_pages_total = 0;
    int64_t p1_pages_total = 0;
    int64_t p3_pages_total = 0;
    double  n_eff_pages = 0.0;
    double  hnorm_mean = 0.0, knorm_mean = 0.0;
    int64_t norm_cnt = 0;

    // Stationary semantic mean (Welford <= ema_warmup_tokens, EMA beyond) + Fixed O(1) Per-Turn Continuity State
    std::vector<double> sem_mean; // [D]
    int64_t sem_seen_total = 0;
    std::vector<float> turn_topic_ema; // [D]
    bool turn_topic_active = false;
    int32_t prev_turn_blocks[8];
    uint32_t prev_turn_gens[8];
    int32_t prev_turn_n = 0;
    int32_t turn_idx = 0;

    BoundedDict   dict;
    TinyLFUSketch sketch;

    // Tier-2.5 Compact Episode / Topic-Direction Gist Bank (strictly O(1) pre-allocated!)
    static constexpr int32_t kEpStems = 16;
    static constexpr int32_t kEpDates = 4;
    int32_t n_ep = 256;
    int32_t ep_d = 256;
    int32_t ep_cur = -1, ep_ptr = 0, ep_cnt = 0;
    int64_t ep_created_total = 0;
    std::vector<float>   ep_gist;    // [n_ep, ep_d]
    std::vector<float>   ep_dir;     // [n_ep, ep_d]
    std::vector<float>   ep_head;    // [n_ep, ep_d]
    std::vector<float>   ep_tail;    // [n_ep, ep_d]
    std::vector<float>   ep_cur_sum; // [ep_d]
    std::vector<uint8_t> ep_valid;   // [n_ep]
    std::vector<uint8_t> ep_prio;    // [n_ep]
    std::vector<int64_t> ep_p0;      // [n_ep]
    std::vector<int64_t> ep_p1;      // [n_ep]
    std::vector<int64_t> ep_hdr_p;   // [n_ep]
    std::vector<int32_t> ep_pcnt;    // [n_ep]
    std::vector<float>   ep_sal_sum; // [n_ep]
    std::vector<uint32_t> ep_hits;   // [n_ep]
    std::vector<uint64_t> ep_stem_h; // [n_ep * kEpStems]
    std::vector<float>   ep_stem_w;  // [n_ep * kEpStems]
    std::vector<uint64_t> ep_date_h; // [n_ep * kEpDates]
    std::vector<float>   tmp_ep_blk_sc; // [n_tot]
    std::vector<int32_t> tmp_ep_blk_id; // [n_tot]

    // Optional SafeTensors-bundled NeuralTopicGistEncoder (fixed O(1) weights + scratch!)
    bool has_gist_encoder = false;
    int32_t gist_d_vec = 0;
    int32_t gist_d_mid = 0;
    std::vector<float> gist_mu_bg;   // [D]
    std::vector<float> gist_whiten;  // [gist_d_vec, D]
    std::vector<float> gist_res_a;   // [gist_d_mid, D]
    std::vector<float> gist_res_b;   // [gist_d_vec, gist_d_mid]
    std::vector<float> tmp_gist_x;   // [D]
    std::vector<float> tmp_gist_mid; // [gist_d_mid]
    std::vector<float> tmp_gist_p;   // [ep_d]
    std::vector<float> tmp_q_raw;    // [D]
    std::vector<float> tmp_q_gist;   // [ep_d]

    // Scratch buffers for zero-allocation routing/coarsening
    std::vector<float> tmp_k_coarsen; // [L_g * Hkv * 64 * Dh]
    std::vector<float> tmp_v_coarsen; // [L_g * Hkv * 64 * Dh]
    std::vector<float> tmp_sem_sims;  // [n_tot]
    std::vector<float> tmp_sem_z;     // [n_tot]
    std::vector<float> tmp_quest_z;   // [n_tot]
    std::vector<float> tmp_q_cen;     // [D]

    // Last telemetry
    double  last_route_ms = 0.0;
    int32_t last_regime = LLAMA_NOESIS_REGIME_CSR;
    bool    last_abstained = false;
    bool    last_used_continuity = false;

    inline size_t kv_blk_off(int32_t li, int32_t h, int32_t b) const {
        return (((static_cast<size_t>(li) * Hkv + h) * n_tot + b) * P) * Dh;
    }
    inline size_t ks_blk_off(int32_t li, int32_t h, int32_t b) const {
        return ((static_cast<size_t>(li) * Hkv + h) * n_tot + b) * Dh;
    }
    inline size_t vs_blk_off(int32_t li, int32_t h, int32_t b) const {
        return ((static_cast<size_t>(li) * Hkv + h) * n_tot + b) * P;
    }
    inline const char * blk_text_ptr(int32_t b) const {
        return block_text.data() + static_cast<size_t>(b) * kTextCapPerBlock;
    }
    inline char * blk_text_mut(int32_t b) {
        return block_text.data() + static_cast<size_t>(b) * kTextCapPerBlock;
    }

    size_t compute_host_bytes() const {
        size_t tot = 0;
        tot += k_q.capacity() * sizeof(int8_t) + (k_s.capacity() + k_zp.capacity()) * sizeof(float);
        tot += v_q.capacity() * sizeof(int8_t) + (v_s.capacity() + v_zp.capacity()) * sizeof(float);
        tot += p_kmin.capacity() * sizeof(float) + p_kmax.capacity() * sizeof(float);
        tot += sem_iso.capacity() * sizeof(float) + sem_ctx.capacity() * sizeof(float);
        tot += slot_pos.capacity() * sizeof(int64_t) + slot_mult.capacity() * sizeof(int32_t);
        tot += slot_log_m.capacity() * sizeof(float) + slot_sal.capacity() * sizeof(float) + slot_tok.capacity() * sizeof(int32_t);
        tot += block_valid.capacity() + block_tier.capacity() + block_state.capacity() + block_prio.capacity();
        tot += block_gen.capacity() * sizeof(uint32_t) + block_sal.capacity() * sizeof(float) + block_hits.capacity() * sizeof(uint32_t);
        tot += block_hits_dec.capacity() * sizeof(float) + block_last_hit_page.capacity() * sizeof(int64_t);
        tot += block_span0.capacity() * sizeof(int64_t) + block_span1.capacity() * sizeof(int64_t);
        tot += block_orig_page.capacity() * sizeof(int64_t) + block_orig_page_end.capacity() * sizeof(int64_t);
        tot += block_log_m_max.capacity() * sizeof(float) + block_text.capacity();
        tot += stage_r_k.capacity() * sizeof(float) + stage_r_v.capacity() * sizeof(float) + stage_r_h.capacity() * sizeof(float);
        tot += sem_mean.capacity() * sizeof(double) + turn_topic_ema.capacity() * sizeof(float);
        for (int i = 0; i < 4; ++i) {
            tot += stage_m[i].k.capacity() * sizeof(float) + stage_m[i].v.capacity() * sizeof(float) + stage_m[i].sem.capacity() * sizeof(float);
            tot += stage_l[i].k.capacity() * sizeof(float) + stage_l[i].v.capacity() * sizeof(float) + stage_l[i].sem.capacity() * sizeof(float);
            tot += stage_xl[i].k.capacity() * sizeof(float) + stage_xl[i].v.capacity() * sizeof(float) + stage_xl[i].sem.capacity() * sizeof(float);
        }
        tot += dict.host_bytes() + sketch.host_bytes();
        tot += (ep_gist.capacity() + ep_dir.capacity() + ep_head.capacity() + ep_tail.capacity() + ep_cur_sum.capacity()) * sizeof(float);
        tot += ep_valid.capacity() + ep_prio.capacity() + (ep_p0.capacity() + ep_p1.capacity() + ep_hdr_p.capacity()) * sizeof(int64_t);
        tot += ep_pcnt.capacity() * sizeof(int32_t) + ep_sal_sum.capacity() * sizeof(float) + ep_hits.capacity() * sizeof(uint32_t);
        tot += ep_stem_h.capacity() * sizeof(uint64_t) + ep_stem_w.capacity() * sizeof(float) + ep_date_h.capacity() * sizeof(uint64_t);
        tot += tmp_ep_blk_sc.capacity() * sizeof(float) + tmp_ep_blk_id.capacity() * sizeof(int32_t);
        tot += (gist_mu_bg.capacity() + gist_whiten.capacity() + gist_res_a.capacity() + gist_res_b.capacity()) * sizeof(float);
        tot += (tmp_gist_x.capacity() + tmp_gist_mid.capacity() + tmp_gist_p.capacity() + tmp_q_raw.capacity() + tmp_q_gist.capacity()) * sizeof(float);
        return tot;
    }

    void project_gist_vec(const float * h_raw, float * out_g) const {
        if (!has_gist_encoder) {
            float nrm = 1e-12f;
            for (int32_t d = 0; d < D; ++d) nrm += h_raw[d] * h_raw[d];
            float inv = 1.0f / std::sqrt(nrm);
            for (int32_t d = 0; d < D; ++d) out_g[d] = h_raw[d] * inv;
            return;
        }
        // Exact NeuralTopicGistEncoder parity:
        // x = h_raw - mu_bg; base = whiten_proj @ x; delta = res_b @ SiLU(res_a @ x); normalize(base + delta)
        std::vector<float> x_buf(D);
        for (int32_t d = 0; d < D; ++d) x_buf[d] = h_raw[d] - gist_mu_bg[d];
        std::vector<float> mid_buf(gist_d_mid, 0.0f);
        for (int32_t m = 0; m < gist_d_mid; ++m) {
            const float * ra = gist_res_a.data() + static_cast<size_t>(m) * D;
            float acc = 0.0f;
            for (int32_t d = 0; d < D; ++d) acc += ra[d] * x_buf[d];
            mid_buf[m] = acc / (1.0f + std::exp(-acc)); // SiLU
        }
        float nrm = 1e-12f;
        for (int32_t g = 0; g < gist_d_vec; ++g) {
            const float * rw = gist_whiten.data() + static_cast<size_t>(g) * D;
            const float * rb = gist_res_b.data()  + static_cast<size_t>(g) * gist_d_mid;
            float acc = 0.0f;
            for (int32_t d = 0; d < D; ++d) acc += rw[d] * x_buf[d];
            for (int32_t m = 0; m < gist_d_mid; ++m) acc += rb[m] * mid_buf[m];
            out_g[g] = acc;
            nrm += acc * acc;
        }
        float inv = 1.0f / std::sqrt(nrm);
        for (int32_t g = 0; g < gist_d_vec; ++g) out_g[g] *= inv;
    }

    void update_quest_for_block(int32_t b) {
        for (int32_t li = 0; li < L_g; ++li) {
            for (int32_t h = 0; h < Hkv; ++h) {
                const float * ks  = k_s.data()  + ks_blk_off(li, h, b);
                const float * kzp = k_zp.data() + ks_blk_off(li, h, b);
                float * mn = p_kmin.data() + ks_blk_off(li, h, b);
                float * mx = p_kmax.data() + ks_blk_off(li, h, b);
                for (int32_t d = 0; d < Dh; ++d) {
                    float rad = 127.0f * ks[d];
                    mn[d] = kzp[d] - rad;
                    mx[d] = kzp[d] + rad;
                }
            }
        }
    }

    void update_sem_ctx(int32_t cur_b, int32_t prev_b) {
        float * c_cur = sem_ctx.data() + static_cast<size_t>(cur_b) * D;
        const float * i_cur = sem_iso.data() + static_cast<size_t>(cur_b) * D;
        bool has_prev = (prev_b >= 0 && prev_b != cur_b && block_valid[prev_b] && block_orig_page_end[prev_b] + 1 == block_orig_page[cur_b]);
        if (!has_prev) {
            std::memcpy(c_cur, i_cur, static_cast<size_t>(D) * sizeof(float));
            return;
        }
        const float * i_prev = sem_iso.data() + static_cast<size_t>(prev_b) * D;
        float wp = cfg.gamma_prev;
        float nrm = 1e-12f;
        for (int32_t d = 0; d < D; ++d) {
            float v = (1.0f - wp) * i_cur[d] + wp * i_prev[d];
            c_cur[d] = v;
            nrm += v * v;
        }
        float inv = 1.0f / std::sqrt(nrm);
        for (int32_t d = 0; d < D; ++d) c_cur[d] *= inv;

        // Back-update prev_b with gamma_next (Carbon MAJOR-4)
        float * c_prev = sem_ctx.data() + static_cast<size_t>(prev_b) * D;
        float wn = cfg.gamma_next;
        float pnrm = 1e-12f;
        for (int32_t d = 0; d < D; ++d) {
            float v = (1.0f - wn) * c_prev[d] + wn * i_cur[d];
            c_prev[d] = v;
            pnrm += v * v;
        }
        float pinv = 1.0f / std::sqrt(pnrm);
        for (int32_t d = 0; d < D; ++d) c_prev[d] *= pinv;
    }

    float class_beta(uint8_t prio) const {
        switch (prio) {
            case LLAMA_NOESIS_PRIO_P0_USER:   return cfg.beta_decay_p0;
            case LLAMA_NOESIS_PRIO_P1_TERM:   return cfg.beta_decay_p1;
            case LLAMA_NOESIS_PRIO_P3_CASUAL: return cfg.beta_decay_p3;
            default:                          return cfg.beta_decay_p2;
        }
    }

    static float class_base_bonus(uint8_t prio) {
        switch (prio) {
            case LLAMA_NOESIS_PRIO_P0_USER:   return 6.0f;
            case LLAMA_NOESIS_PRIO_P1_TERM:   return 3.0f;
            case LLAMA_NOESIS_PRIO_P3_CASUAL: return -3.0f;
            default:                          return 0.0f;
        }
    }

    float decayed_hits(int32_t b, int64_t now_page) const {
        float h = block_hits_dec[b];
        if (h <= 0.0f) return 0.0f;
        int64_t dt = std::max<int64_t>(0, now_page - block_last_hit_page[b]);
        if (dt == 0 || cfg.hit_decay_pages <= 0.0f) return h;
        double arg = -static_cast<double>(dt) / static_cast<double>(cfg.hit_decay_pages);
        if (arg < -60.0) return 0.0f;
        return static_cast<float>(static_cast<double>(h) * std::exp(arg));
    }

    void record_block_hit(int32_t b, int64_t now_page) {
        float h = decayed_hits(b, now_page);
        block_hits_dec[b] = h + 1.0f;
        block_last_hit_page[b] = now_page;
        if (block_hits[b] < 0x7FFFFFFFU) block_hits[b]++;
    }

    float block_utility(int32_t b, int64_t now_page) const {
        if (!block_valid[b] || block_state[b] == LLAMA_NOESIS_STATE_REVOKED) return -1e6f;
        if (block_state[b] == LLAMA_NOESIS_STATE_SUPERSEDED) return -4.0f;
        if (!cfg.enable_priority_decay) {
            return block_sal[b] + 0.5f * std::log1p(static_cast<float>(block_hits[b]));
        }
        uint8_t prio = block_prio[b];
        float h_dec = decayed_hits(b, now_page);
        int64_t ref_page = std::max(block_orig_page_end[b], block_last_hit_page[b]);
        double age = static_cast<double>(std::max<int64_t>(0, now_page - ref_page));
        double tau = std::max(1.0, static_cast<double>(cfg.decay_tau_pages));
        float time_pen = class_beta(prio) * static_cast<float>(std::log1p(age / tau));
        return block_sal[b] + class_base_bonus(prio) + 0.65f * std::log1p(h_dec) - time_pen;
    }

    void quantize_and_store_block(
            int32_t dst_b,
            uint8_t tier,
            const float * kf, // [L_g, Hkv, P, Dh]
            const float * vf, // [L_g, Hkv, P, Dh]
            const float * sem_p,
            const int64_t * spos,
            const int32_t * smult,
            const float * ssal,
            const int32_t * stok,
            int64_t op0,
            int64_t op1,
            uint8_t state,
            const char * txt,
            const float * slog_m = nullptr,
            uint8_t prio = LLAMA_NOESIS_PRIO_P2_NORMAL) {
        block_gen[dst_b] += 1U;
        block_tier[dst_b] = tier;
        block_valid[dst_b] = 1;
        block_state[dst_b] = state;
        block_prio[dst_b] = prio;
        block_hits[dst_b] = 0U;
        block_hits_dec[dst_b] = 0.0f;
        block_last_hit_page[dst_b] = op1;
        block_orig_page[dst_b] = op0;
        block_orig_page_end[dst_b] = op1;

        int64_t sp0 = spos[0], sp1 = spos[0];
        float sal_sum = 0.0f, lm_max = 0.0f;
        for (int32_t s = 0; s < P; ++s) {
            size_t si = static_cast<size_t>(dst_b) * P + s;
            slot_pos[si] = spos[s];
            slot_mult[si] = smult[s];
            float lm = slog_m ? slog_m[s] : ((smult[s] > 1) ? std::log(static_cast<float>(smult[s])) : 0.0f);
            slot_log_m[si] = lm;
            slot_sal[si] = ssal[s];
            slot_tok[si] = stok[s];
            if (spos[s] < sp0) sp0 = spos[s];
            if (spos[s] > sp1) sp1 = spos[s];
            if (lm > lm_max) lm_max = lm;
            sal_sum += ssal[s];
        }
        block_span0[dst_b] = sp0;
        block_span1[dst_b] = sp1;
        block_sal[dst_b] = sal_sum / static_cast<float>(P);
        block_log_m_max[dst_b] = lm_max;

        // Carbon CRITICAL-1: Zero-cancellation asymmetric per-channel INT8 Key & per-token INT8 Value
        for (int32_t li = 0; li < L_g; ++li) {
            for (int32_t h = 0; h < Hkv; ++h) {
                const float * ksrc = kf + (static_cast<size_t>(li) * Hkv + h) * P * Dh;
                const float * vsrc = vf + (static_cast<size_t>(li) * Hkv + h) * P * Dh;
                int8_t * kq  = k_q.data()  + kv_blk_off(li, h, dst_b);
                float  * ks  = k_s.data()  + ks_blk_off(li, h, dst_b);
                float  * kzp = k_zp.data() + ks_blk_off(li, h, dst_b);
                int8_t * vq  = v_q.data()  + kv_blk_off(li, h, dst_b);
                float  * vs  = v_s.data()  + vs_blk_off(li, h, dst_b);
                float  * vzp = v_zp.data() + vs_blk_off(li, h, dst_b);

                for (int32_t d = 0; d < Dh; ++d) {
                    float lo = ksrc[d], hi = ksrc[d];
                    for (int32_t s = 1; s < P; ++s) {
                        float val = ksrc[s * Dh + d];
                        if (val < lo) lo = val;
                        if (val > hi) hi = val;
                    }
                    float zp = 0.5f * (lo + hi);
                    float hr = std::max(1e-6f, std::max(std::fabs(hi - zp), std::fabs(lo - zp)));
                    float sc = hr / 127.0f;
                    kzp[d] = zp;
                    ks[d]  = sc;
                    float inv = 1.0f / sc;
                    for (int32_t s = 0; s < P; ++s) {
                        int qv = static_cast<int>(std::lrintf((ksrc[s * Dh + d] - zp) * inv));
                        kq[s * Dh + d] = static_cast<int8_t>(std::max(-127, std::min(127, qv)));
                    }
                }
                for (int32_t s = 0; s < P; ++s) {
                    float lo = vsrc[s * Dh], hi = vsrc[s * Dh];
                    for (int32_t d = 1; d < Dh; ++d) {
                        float val = vsrc[s * Dh + d];
                        if (val < lo) lo = val;
                        if (val > hi) hi = val;
                    }
                    float zp = 0.5f * (lo + hi);
                    float hr = std::max(1e-6f, std::max(std::fabs(hi - zp), std::fabs(lo - zp)));
                    float sc = hr / 127.0f;
                    vzp[s] = zp;
                    vs[s]  = sc;
                    float inv = 1.0f / sc;
                    for (int32_t d = 0; d < Dh; ++d) {
                        int qv = static_cast<int>(std::lrintf((vsrc[s * Dh + d] - zp) * inv));
                        vq[s * Dh + d] = static_cast<int8_t>(std::max(-127, std::min(127, qv)));
                    }
                }
            }
        }
        std::memcpy(sem_iso.data() + static_cast<size_t>(dst_b) * D, sem_p, static_cast<size_t>(D) * sizeof(float));
        if (txt) {
            std::strncpy(blk_text_mut(dst_b), txt, kTextCapPerBlock - 1);
            blk_text_mut(dst_b)[kTextCapPerBlock - 1] = '\0';
        } else {
            blk_text_mut(dst_b)[0] = '\0';
        }
        update_quest_for_block(dst_b);
    }

    void copy_block_to_stage(int32_t src_b, StageBlock & dst) const {
        for (int32_t li = 0; li < L_g; ++li) {
            for (int32_t h = 0; h < Hkv; ++h) {
                const int8_t * kq  = k_q.data()  + kv_blk_off(li, h, src_b);
                const float  * ks  = k_s.data()  + ks_blk_off(li, h, src_b);
                const float  * kzp = k_zp.data() + ks_blk_off(li, h, src_b);
                const int8_t * vq  = v_q.data()  + kv_blk_off(li, h, src_b);
                const float  * vs  = v_s.data()  + vs_blk_off(li, h, src_b);
                const float  * vzp = v_zp.data() + vs_blk_off(li, h, src_b);
                float * kd = dst.k.data() + (static_cast<size_t>(li) * Hkv + h) * P * Dh;
                float * vd = dst.v.data() + (static_cast<size_t>(li) * Hkv + h) * P * Dh;
                for (int32_t s = 0; s < P; ++s) {
                    float vsc = vs[s];
                    float vz  = vzp[s];
                    for (int32_t d = 0; d < Dh; ++d) {
                        kd[s * Dh + d] = static_cast<float>(kq[s * Dh + d]) * ks[d] + kzp[d];
                        vd[s * Dh + d] = static_cast<float>(vq[s * Dh + d]) * vsc + vz;
                    }
                }
            }
        }
        std::memcpy(dst.sem.data(), sem_iso.data() + static_cast<size_t>(src_b) * D, static_cast<size_t>(D) * sizeof(float));
        for (int32_t s = 0; s < P; ++s) {
            size_t si = static_cast<size_t>(src_b) * P + s;
            dst.pos[s]  = slot_pos[si];
            dst.mult[s] = slot_mult[si];
            dst.sal[s]  = slot_sal[si];
            dst.tok[s]  = slot_tok[si];
        }
        dst.orig_p0 = block_orig_page[src_b];
        dst.orig_p1 = block_orig_page_end[src_b];
        dst.state   = block_state[src_b];
        dst.prio    = block_prio[src_b];
        std::memcpy(dst.text, blk_text_ptr(src_b), kTextCapPerBlock);
    }

    // SPEC §4.4 Phase-Aligned RoPE Coarsening (4 blocks = 64 slots -> 1 block = P=16 slots, exact multiplicity conservation!)
    void coarsen_4_to_1(const StageBlock stages[4], int32_t n_anchors, uint8_t dst_tier, int32_t dst_b, int32_t prev_same_tier) {
        const int32_t N_in = 4 * P;
        std::vector<int64_t> in_pos(N_in);
        std::vector<int32_t> in_mult(N_in);
        std::vector<float>   in_sal(N_in);
        std::vector<int32_t> in_tok(N_in);
        for (int32_t g = 0; g < 4; ++g) {
            for (int32_t s = 0; s < P; ++s) {
                int32_t idx = g * P + s;
                in_pos[idx]  = stages[g].pos[s];
                in_mult[idx] = stages[g].mult[s];
                in_sal[idx]  = stages[g].sal[s];
                in_tok[idx]  = stages[g].tok[s];
            }
        }

        // Select up to n_anchors verbatim (m==1) slots with highest salience
        std::vector<int32_t> raw_cands;
        for (int32_t i = 0; i < N_in; ++i) if (in_mult[i] == 1) raw_cands.push_back(i);
        std::stable_sort(raw_cands.begin(), raw_cands.end(), [&](int32_t a, int32_t b) {
            if (std::fabs(in_sal[a] - in_sal[b]) > 1e-7f) return in_sal[a] > in_sal[b];
            return in_pos[a] < in_pos[b];
        });
        int32_t A = std::min(n_anchors, static_cast<int32_t>(raw_cands.size()));
        int32_t B = P - A;
        std::vector<uint8_t> is_anc(N_in, 0);
        for (int32_t a = 0; a < A; ++a) is_anc[raw_cands[a]] = 1;

        std::vector<int32_t> bg_idx;
        bg_idx.reserve(N_in - A);
        int64_t bg_mult_tot = 0;
        for (int32_t i = 0; i < N_in; ++i) {
            if (!is_anc[i]) { bg_idx.push_back(i); bg_mult_tot += in_mult[i]; }
        }

        // Partition background into B contiguous groups with balanced cumulative multiplicity
        std::vector<std::vector<int32_t>> groups(B);
        int32_t n_bg = static_cast<int32_t>(bg_idx.size());
        int32_t cur_i = 0;
        int64_t rem_m = bg_mult_tot;
        for (int32_t b = 0; b < B; ++b) {
            int32_t rem_b = B - b;
            int32_t max_take = (n_bg - cur_i) - (rem_b - 1);
            double target = static_cast<double>(rem_m) / static_cast<double>(rem_b);
            int64_t acc = 0;
            int32_t taken = 0;
            while (cur_i < n_bg && taken < max_take) {
                int32_t ii = bg_idx[cur_i];
                if (taken > 0 && static_cast<double>(acc + in_mult[ii]) > target * 1.15) break;
                groups[b].push_back(ii);
                acc += in_mult[ii];
                rem_m -= in_mult[ii];
                cur_i++;
                taken++;
                if (b + 1 < B && static_cast<double>(acc) >= target) break;
            }
            if (b + 1 == B) {
                while (cur_i < n_bg) { groups[b].push_back(bg_idx[cur_i++]); }
            }
        }

        // Assemble P output slots (A anchors + B phase-aligned prototypes)
        std::vector<float> out_k(static_cast<size_t>(L_g) * Hkv * P * Dh, 0.0f);
        std::vector<float> out_v(static_cast<size_t>(L_g) * Hkv * P * Dh, 0.0f);
        std::vector<int64_t> out_pos(P, 0);
        std::vector<int32_t> out_mult(P, 1);
        std::vector<float>   out_log_m(P, 0.0f);
        std::vector<float>   out_sal(P, 0.0f);
        std::vector<int32_t> out_tok(P, -1);

        int32_t out_s = 0;
        for (int32_t a = 0; a < A; ++a) {
            int32_t ii = raw_cands[a];
            int32_t g = ii / P, s = ii % P;
            out_pos[out_s]   = in_pos[ii];
            out_mult[out_s]  = 1;
            out_log_m[out_s] = 0.0f;
            out_sal[out_s]   = in_sal[ii];
            out_tok[out_s]   = in_tok[ii];
            for (int32_t li = 0; li < L_g; ++li) {
                for (int32_t h = 0; h < Hkv; ++h) {
                    const float * ks = stages[g].k.data() + ((static_cast<size_t>(li) * Hkv + h) * P + s) * Dh;
                    const float * vs = stages[g].v.data() + ((static_cast<size_t>(li) * Hkv + h) * P + s) * Dh;
                    float * kd = out_k.data() + ((static_cast<size_t>(li) * Hkv + h) * P + out_s) * Dh;
                    float * vd = out_v.data() + ((static_cast<size_t>(li) * Hkv + h) * P + out_s) * Dh;
                    std::memcpy(kd, ks, static_cast<size_t>(Dh) * sizeof(float));
                    std::memcpy(vd, vs, static_cast<size_t>(Dh) * sizeof(float));
                }
            }
            out_s++;
        }

        std::vector<float> k_rot_buf(Dh);
        for (int32_t b = 0; b < B; ++b) {
            int32_t mc = 0;
            double p_num = 0.0;
            float sal_max = 0.0f;
            int32_t rep_tok = -1;
            for (int32_t ii : groups[b]) {
                mc += in_mult[ii];
                p_num += static_cast<double>(in_mult[ii]) * static_cast<double>(in_pos[ii]);
                if (in_sal[ii] >= sal_max) { sal_max = in_sal[ii]; rep_tok = in_tok[ii]; }
            }
            int64_t pc = static_cast<int64_t>(std::llround(p_num / static_cast<double>(std::max(1, mc))));
            out_pos[out_s]  = pc;
            out_mult[out_s] = std::max(1, mc);
            out_sal[out_s]  = sal_max;
            out_tok[out_s]  = rep_tok;
            float inv_mc = 1.0f / static_cast<float>(std::max(1, mc));

            // v2.4 RMS-preserving Circular-Resultant attenuation `sqrt(r_j)` on RoPE pairs:
            // preserves low-frequency phase alignment (r_j -> 1) while suppressing high-frequency aliasing.
            const bool apply_cr = cfg.enable_phase_aligned_coarsening && !inv_freq_f64.empty() && groups[b].size() > 1;
            const int32_t half_rot = apply_cr ? std::min<int32_t>(rotary_dim / 2, static_cast<int32_t>(inv_freq_f64.size())) : 0;
            std::vector<float> r_pair;
            if (apply_cr && half_rot > 0) {
                r_pair.assign(static_cast<size_t>(half_rot), 1.0f);
                for (int32_t j = 0; j < half_rot; ++j) {
                    double cb = 0.0, sb = 0.0;
                    for (int32_t ii : groups[b]) {
                        double w_i = static_cast<double>(in_mult[ii]) * static_cast<double>(inv_mc);
                        double ang = static_cast<double>(in_pos[ii] - pc) * inv_freq_f64[j];
                        cb += w_i * std::cos(ang);
                        sb += w_i * std::sin(ang);
                    }
                    double r2 = std::min(1.0, std::max(0.0, cb * cb + sb * sb));
                    r_pair[j] = static_cast<float>(std::sqrt(std::sqrt(r2)));
                }
            }

            double rho_sum = 0.0;
            int32_t rho_cnt = 0;
            for (int32_t li = 0; li < L_g; ++li) {
                for (int32_t h = 0; h < Hkv; ++h) {
                    float * kd = out_k.data() + ((static_cast<size_t>(li) * Hkv + h) * P + out_s) * Dh;
                    float * vd = out_v.data() + ((static_cast<size_t>(li) * Hkv + h) * P + out_s) * Dh;
                    double w_norm_sum = 0.0;
                    for (int32_t ii : groups[b]) {
                        int32_t g = ii / P, s = ii % P;
                        const float * ks = stages[g].k.data() + ((static_cast<size_t>(li) * Hkv + h) * P + s) * Dh;
                        const float * vs = stages[g].v.data() + ((static_cast<size_t>(li) * Hkv + h) * P + s) * Dh;
                        float w = static_cast<float>(in_mult[ii]) * inv_mc;
                        double kn2 = 0.0;
                        if (cfg.enable_phase_aligned_coarsening && !inv_freq_f64.empty()) {
                            std::memcpy(k_rot_buf.data(), ks, static_cast<size_t>(Dh) * sizeof(float));
                            rotate_key_fp64(k_rot_buf.data(), Dh, rotary_dim, inv_freq_f64.data(), pc - in_pos[ii], cfg.rope_interleaved);
                            for (int32_t d = 0; d < Dh; ++d) {
                                kd[d] += w * k_rot_buf[d];
                                vd[d] += w * vs[d];
                                kn2 += static_cast<double>(k_rot_buf[d]) * static_cast<double>(k_rot_buf[d]);
                            }
                        } else {
                            for (int32_t d = 0; d < Dh; ++d) {
                                kd[d] += w * ks[d];
                                vd[d] += w * vs[d];
                                kn2 += static_cast<double>(ks[d]) * static_cast<double>(ks[d]);
                            }
                        }
                        w_norm_sum += static_cast<double>(w) * std::sqrt(kn2);
                    }
                    if (apply_cr && half_rot > 0) {
                        if (cfg.rope_interleaved) {
                            for (int32_t j = 0; j < half_rot; ++j) {
                                if (2 * j + 1 < Dh) {
                                    kd[2 * j]     *= r_pair[j];
                                    kd[2 * j + 1] *= r_pair[j];
                                }
                            }
                        } else {
                            for (int32_t j = 0; j < half_rot; ++j) {
                                kd[j] *= r_pair[j];
                                if (j + half_rot < Dh) kd[j + half_rot] *= r_pair[j];
                            }
                        }
                    }
                    double mean_n2 = 0.0;
                    for (int32_t d = 0; d < Dh; ++d) mean_n2 += static_cast<double>(kd[d]) * static_cast<double>(kd[d]);
                    if (w_norm_sum > 1e-8) {
                        double r_lh = std::min(1.0, std::max(0.0, std::sqrt(mean_n2) / w_norm_sum));
                        rho_sum += r_lh;
                        rho_cnt++;
                    }
                }
            }
            if (mc > 1) {
                double rho = (rho_cnt > 0) ? (rho_sum / static_cast<double>(rho_cnt)) : 1.0;
                double m_eff = 1.0 + static_cast<double>(mc - 1) * (rho * rho);
                out_log_m[out_s] = static_cast<float>(std::log(std::max(1.0, m_eff)));
            } else {
                out_log_m[out_s] = 0.0f;
            }
            out_s++;
        }

        // Sort output P slots chronologically by representative position
        std::vector<int32_t> perm(P);
        std::iota(perm.begin(), perm.end(), 0);
        std::stable_sort(perm.begin(), perm.end(), [&](int32_t a, int32_t b) { return out_pos[a] < out_pos[b]; });
        std::vector<float> sk(out_k.size()), sv(out_v.size());
        std::vector<int64_t> spos(P);
        std::vector<int32_t> smult(P), stok(P);
        std::vector<float> ssal(P), slog_m(P);
        for (int32_t s = 0; s < P; ++s) {
            int32_t ps = perm[s];
            spos[s] = out_pos[ps]; smult[s] = out_mult[ps]; slog_m[s] = out_log_m[ps]; ssal[s] = out_sal[ps]; stok[s] = out_tok[ps];
            for (int32_t li = 0; li < L_g; ++li) {
                for (int32_t h = 0; h < Hkv; ++h) {
                    std::memcpy(
                        sk.data() + ((static_cast<size_t>(li) * Hkv + h) * P + s) * Dh,
                        out_k.data() + ((static_cast<size_t>(li) * Hkv + h) * P + ps) * Dh,
                        static_cast<size_t>(Dh) * sizeof(float));
                    std::memcpy(
                        sv.data() + ((static_cast<size_t>(li) * Hkv + h) * P + s) * Dh,
                        out_v.data() + ((static_cast<size_t>(li) * Hkv + h) * P + ps) * Dh,
                        static_cast<size_t>(Dh) * sizeof(float));
                }
            }
        }

        // Mean normalized semantic centroid across the 4 stages
        std::vector<float> sem_m(D, 0.0f);
        float snrm = 1e-12f;
        for (int32_t g = 0; g < 4; ++g)
            for (int32_t d = 0; d < D; ++d) sem_m[d] += stages[g].sem[d];
        for (int32_t d = 0; d < D; ++d) snrm += sem_m[d] * sem_m[d];
        float sinv = 1.0f / std::sqrt(snrm);
        for (int32_t d = 0; d < D; ++d) sem_m[d] *= sinv;

        // Combine belief state, highest urgency priority class, & truncated summary text
        uint8_t comb_st = LLAMA_NOESIS_STATE_ACTIVE;
        uint8_t comb_prio = LLAMA_NOESIS_PRIO_P3_CASUAL;
        bool any_rev = false, all_sup = true;
        char comb_txt[kTextCapPerBlock];
        comb_txt[0] = '\0';
        for (int32_t g = 0; g < 4; ++g) {
            if (stages[g].state == LLAMA_NOESIS_STATE_REVOKED) any_rev = true;
            if (stages[g].state != LLAMA_NOESIS_STATE_SUPERSEDED) all_sup = false;
            if (stages[g].prio < comb_prio) comb_prio = stages[g].prio;
            size_t cur_l = std::strlen(comb_txt);
            if (cur_l + 4 < static_cast<size_t>(kTextCapPerBlock)) {
                std::strncat(comb_txt, stages[g].text, static_cast<size_t>(kTextCapPerBlock - 1) - cur_l);
            }
        }
        if (any_rev) comb_st = LLAMA_NOESIS_STATE_REVOKED;
        else if (all_sup) comb_st = LLAMA_NOESIS_STATE_SUPERSEDED;

        quantize_and_store_block(
            dst_b, dst_tier, sk.data(), sv.data(), sem_m.data(),
            spos.data(), smult.data(), ssal.data(), stok.data(),
            stages[0].orig_p0, stages[3].orig_p1, comb_st, comb_txt, slog_m.data(), comb_prio);
        update_sem_ctx(dst_b, prev_same_tier);

        // Re-register surviving anchor token IDs in O(A) (skip for P3 casual)
        if (comb_prio != LLAMA_NOESIS_PRIO_P3_CASUAL) {
            for (int32_t s = 0; s < P; ++s) {
                if (smult[s] == 1 && stok[s] >= 0) {
                    uint64_t kh = hash_tok_key(stok[s]);
                    uint32_t sfreq = sketch.estimate(kh);
                    bool allow_ev = !cfg.enable_priority_decay || (comb_prio <= LLAMA_NOESIS_PRIO_P1_TERM) || (sfreq >= 2U);
                    dict.register_posting(
                        kh, dst_b, block_gen[dst_b], block_gen.data(),
                        1, std::min(1.5f, std::max(0.4f, ssal[s] * 0.5f)), comb_st, false,
                        comb_prio, allow_ev, std::max<uint32_t>(1U, sfreq));
                }
            }
        }
    }

    int32_t pick_tier_xl_slot(float new_util) {
        if (n_xl <= 0) return -1;
        if (xl_cnt < n_xl) {
            int32_t dst = xl_off + xl_cnt;
            xl_cnt++;
            return dst;
        }
        int32_t worst_b = -1;
        float worst_p = std::numeric_limits<float>::infinity();
        for (int32_t i = 0; i < n_xl; ++i) {
            int32_t gb = xl_off + i;
            float p = block_utility(gb, sealed_pages_total);
            if (p < worst_p) { worst_p = p; worst_b = gb; }
        }
        return (worst_b >= 0 && new_util > worst_p) ? worst_b : -1;
    }

    int32_t pick_tier_l_slot(float new_util) {
        if (l_cnt < n_l) {
            int32_t dst = l_off + l_cnt;
            l_cnt++;
            return dst;
        }
        int32_t worst_b = -1;
        float worst_p = std::numeric_limits<float>::infinity();
        for (int32_t i = 0; i < n_l; ++i) {
            int32_t gb = l_off + i;
            float p = block_utility(gb, sealed_pages_total);
            if (p < worst_p) { worst_p = p; worst_b = gb; }
        }
        return (worst_b >= 0 && new_util > worst_p) ? worst_b : -1;
    }

    int32_t pick_tier_d_slot(float eff_spec, uint8_t prio) {
        if (n_d <= 0 || prio == LLAMA_NOESIS_PRIO_P3_CASUAL) return -1;
        // Partitioned Tier-D: [0..n_d_p0-1] dedicated to P0 user directives; [n_d_p0..n_d-1] for P1 terms/codes.
        // P1/P2 can NEVER evict a P0 user directive!
        int32_t part_begin = 0, part_end = n_d;
        bool is_p0 = (prio == LLAMA_NOESIS_PRIO_P0_USER);
        if (cfg.enable_priority_decay && n_d >= 2) {
            if (is_p0) {
                part_begin = 0;
                part_end = n_d_p0;
            } else {
                part_begin = n_d_p0;
                part_end = n_d;
            }
        }
        for (int32_t i = part_begin; i < part_end; ++i) {
            int32_t gb = d_off + i;
            if (!block_valid[gb] || block_state[gb] == LLAMA_NOESIS_STATE_EMPTY ||
                block_state[gb] == LLAMA_NOESIS_STATE_REVOKED) {
                if (!block_valid[gb]) {
                    d_cnt++;
                    if (i < n_d_p0) d_p0_cnt++;
                    else d_p1_cnt++;
                }
                return gb;
            }
        }
        // Partition full: Superseded-Code Shield + ACT-R time-decayed utility replacement
        int32_t new_cls = is_p0 ? 6 : ((eff_spec >= 1.40f) ? 5 : 3);
        const double tau = std::max(1.0, static_cast<double>(cfg.decay_tau_pages));
        const double beta_p = static_cast<double>(class_beta(prio));
        int32_t worst_b = -1;
        int32_t worst_cls = 999;
        float worst_p = std::numeric_limits<float>::infinity();
        for (int32_t i = part_begin; i < part_end; ++i) {
            int32_t gb = d_off + i;
            int32_t cls_i = 3;
            float p = 0.0f;
            float h_dec = cfg.enable_priority_decay ? decayed_hits(gb, sealed_pages_total) : static_cast<float>(block_hits[gb]);
            int64_t ref_p = std::max(block_orig_page_end[gb], block_last_hit_page[gb]);
            double age = static_cast<double>(std::max<int64_t>(0, sealed_pages_total - ref_p));
            float t_pen = cfg.enable_priority_decay ? static_cast<float>(beta_p * std::log1p(age / tau)) : 0.0f;
            if (block_state[gb] == LLAMA_NOESIS_STATE_SUPERSEDED) {
                cls_i = (dict.tier_d_spec[i] >= 1.40f) ? 4 : 2;
                p = dict.tier_d_spec[i] - t_pen;
            } else {
                cls_i = (block_prio[gb] == LLAMA_NOESIS_PRIO_P0_USER) ? 6 : ((dict.tier_d_spec[i] >= 1.40f) ? 5 : 3);
                p = dict.tier_d_spec[i] + 0.55f * std::log1p(h_dec) - t_pen;
            }
            if (cls_i < worst_cls || (cls_i == worst_cls && p < worst_p)) {
                worst_cls = cls_i;
                worst_p = p;
                worst_b = gb;
            }
        }
        return (worst_b >= 0 && (worst_cls < new_cls || (worst_cls == new_cls && eff_spec > worst_p))) ? worst_b : -1;
    }

    void promote_l_to_xl(int32_t src_l) {
        if (n_xl <= 0) return;
        copy_block_to_stage(src_l, stage_xl[stage_xl_len]);
        stage_xl_len++;
        if (stage_xl_len == 4) {
            float avg_sal = 0.0f;
            uint8_t comb_prio = LLAMA_NOESIS_PRIO_P3_CASUAL;
            int64_t max_op1 = -1;
            for (int g = 0; g < 4; ++g) {
                if (stage_xl[g].prio < comb_prio) comb_prio = stage_xl[g].prio;
                if (stage_xl[g].orig_p1 > max_op1) max_op1 = stage_xl[g].orig_p1;
                for (int s = 0; s < P; ++s) avg_sal += stage_xl[g].sal[s];
            }
            avg_sal /= static_cast<float>(4 * P);
            double age = static_cast<double>(std::max<int64_t>(0, sealed_pages_total - max_op1));
            double tau = std::max(1.0, static_cast<double>(cfg.decay_tau_pages));
            float new_util = cfg.enable_priority_decay
                ? (avg_sal + class_base_bonus(comb_prio) - class_beta(comb_prio) * static_cast<float>(std::log1p(age / tau)))
                : avg_sal;
            // Drop pure-casual macro blocks once XL is full
            if (!(cfg.enable_priority_decay && comb_prio == LLAMA_NOESIS_PRIO_P3_CASUAL && xl_cnt >= n_xl)) {
                int32_t dst_xl = pick_tier_xl_slot(new_util);
                if (dst_xl >= 0) {
                    coarsen_4_to_1(stage_xl, cfg.xl_anchors, LLAMA_NOESIS_TIER_XL, dst_xl, -1);
                }
            }
            stage_xl_len = 0;
        }
    }

    void promote_m_to_l(int32_t src_m) {
        copy_block_to_stage(src_m, stage_l[stage_l_len]);
        stage_l_len++;
        if (stage_l_len == 4) {
            if (n_xl > 0) {
                int32_t dst_l = l_off + l_ptr;
                if (block_valid[dst_l]) promote_l_to_xl(dst_l);
                coarsen_4_to_1(stage_l, cfg.long_anchors, LLAMA_NOESIS_TIER_L, dst_l, last_l_blk);
                last_l_blk = dst_l;
                l_ptr = (l_ptr + 1) % n_l;
                if (l_cnt < n_l) l_cnt++;
            } else {
                float avg_sal = 0.0f;
                uint8_t comb_prio = LLAMA_NOESIS_PRIO_P3_CASUAL;
                int64_t max_op1 = -1;
                for (int g = 0; g < 4; ++g) {
                    if (stage_l[g].prio < comb_prio) comb_prio = stage_l[g].prio;
                    if (stage_l[g].orig_p1 > max_op1) max_op1 = stage_l[g].orig_p1;
                    for (int s = 0; s < P; ++s) avg_sal += stage_l[g].sal[s];
                }
                avg_sal /= static_cast<float>(4 * P);
                double age = static_cast<double>(std::max<int64_t>(0, sealed_pages_total - max_op1));
                double tau = std::max(1.0, static_cast<double>(cfg.decay_tau_pages));
                float new_util = cfg.enable_priority_decay
                    ? (avg_sal + class_base_bonus(comb_prio) - class_beta(comb_prio) * static_cast<float>(std::log1p(age / tau)))
                    : avg_sal;
                int32_t dst_l = pick_tier_l_slot(new_util);
                if (dst_l >= 0) {
                    coarsen_4_to_1(stage_l, cfg.long_anchors, LLAMA_NOESIS_TIER_L, dst_l, -1);
                }
            }
            stage_l_len = 0;
        }
    }

    void promote_r_to_m(int32_t src_r) {
        copy_block_to_stage(src_r, stage_m[stage_m_len]);
        stage_m_len++;
        if (stage_m_len == 4) {
            int32_t dst_m = m_off + m_ptr;
            if (block_valid[dst_m]) promote_m_to_l(dst_m);
            coarsen_4_to_1(stage_m, cfg.mid_anchors, LLAMA_NOESIS_TIER_M, dst_m, last_m_blk);
            last_m_blk = dst_m;
            m_ptr = (m_ptr + 1) % n_m;
            if (m_cnt < n_m) m_cnt++;
            stage_m_len = 0;
        }
    }

    void seal_stage_r_page() {
        int64_t page_id = sealed_pages_total++;
        n_eff_pages += 1.0;
        if (cfg.idf_window_pages > 0 && sealed_pages_total > 0 &&
            (sealed_pages_total % static_cast<int64_t>(cfg.idf_window_pages)) == 0) {
            n_eff_pages *= 0.5;
            sketch.halve_cms();
            dict.halve_df();
        }
        if (cfg.dk_reset_pages > 0 && sealed_pages_total > 0 &&
            (sealed_pages_total % static_cast<int64_t>(cfg.dk_reset_pages)) == 0) {
            sketch.reset_doorkeeper();
        }
        dict.n_eff_pages = n_eff_pages;
        dict.now_page = page_id;
        dict.decay_tau_pages = cfg.decay_tau_pages;
        dict.enable_priority_decay = cfg.enable_priority_decay;

        std::string page_txt(stage_r_text);
        const double N_eff = std::max(1.0, n_eff_pages);

        auto ids_nodate = extract_identifiers(page_txt, true);
        auto ids_all    = extract_identifiers(page_txt, false);
        std::unordered_set<std::string> id_norms;
        for (const auto & e : ids_nodate) id_norms.insert(e.norm);
        auto c_stems = extract_content_stems(page_txt, id_norms);

        // Touch W-TinyLFU Doorkeeper + CMS for identifiers and content stems (strictly O(1)!)
        bool has_recurring_term = false;
        std::vector<std::pair<bool, uint32_t>> id_sketch_info(ids_all.size(), {false, 1U});
        for (size_t i = 0; i < std::min<size_t>(10, ids_all.size()); ++i) {
            uint64_t kh = hash_str_key(ids_all[i].norm, 2);
            uint32_t est = 1U;
            bool passed = sketch.touch(kh, est);
            id_sketch_info[i] = {passed, est};
            if (passed && ids_all[i].spec >= 0.95f && static_cast<double>(est) <= 0.20 * N_eff + 4.0) {
                has_recurring_term = true;
            }
        }
        std::vector<std::pair<bool, uint32_t>> stem_sketch_info(c_stems.size(), {false, 1U});
        for (size_t i = 0; i < std::min<size_t>(12, c_stems.size()); ++i) {
            uint64_t csh = hash_str_key(c_stems[i], 3);
            uint32_t est = 1U;
            bool passed = sketch.touch(csh, est);
            stem_sketch_info[i] = {passed, est};
        }

        float max_rare_spec = 0.0f, max_id_spec = 0.0f;
        for (const auto & e : ids_nodate) {
            if (e.spec > max_id_spec) max_id_spec = e.spec;
            uint32_t df = dict.lookup_df(hash_str_key(e.norm, 2));
            float rsp = e.spec / (1.0f + 0.5f * static_cast<float>(df));
            if (rsp > max_rare_spec) max_rare_spec = rsp;
        }

        // Priority Classification (P0 User Directive / P1 Terminology & Codes / P2 Normal / P3 Casual)
        const bool is_rev = has_revision_marker(page_txt);
        const bool is_dir = has_user_directive_marker(page_txt);
        const bool is_def = has_definition_marker(page_txt);
        const bool is_cas = has_casual_chatter_marker(page_txt);
        const bool is_code_pg = has_code_syntax(page_txt);
        uint8_t page_prio = LLAMA_NOESIS_PRIO_P2_NORMAL;
        if (stage_r_prio_hint <= LLAMA_NOESIS_PRIO_P3_CASUAL) {
            page_prio = stage_r_prio_hint;
        } else if (cfg.enable_priority_decay) {
            if (is_dir) {
                page_prio = LLAMA_NOESIS_PRIO_P0_USER;
            } else if (is_def || max_id_spec >= 1.25f || has_recurring_term || (is_rev && max_id_spec >= 0.70f)) {
                page_prio = LLAMA_NOESIS_PRIO_P1_TERM;
            } else if (!page_txt.empty() && !is_code_pg && ids_nodate.empty() &&
                       (is_cas || (c_stems.size() <= 1 && page_txt.size() <= 48))) {
                page_prio = LLAMA_NOESIS_PRIO_P3_CASUAL;
            } else {
                page_prio = LLAMA_NOESIS_PRIO_P2_NORMAL;
            }
        }
        if (page_prio == LLAMA_NOESIS_PRIO_P0_USER) p0_pages_total++;
        else if (page_prio == LLAMA_NOESIS_PRIO_P1_TERM) p1_pages_total++;
        else if (page_prio == LLAMA_NOESIS_PRIO_P3_CASUAL) p3_pages_total++;

        double mean_h = hnorm_mean + 1e-6;
        double mean_k = knorm_mean + 1e-6;
        std::vector<float> tok_sal(P, 0.0f);
        float max_sal = 0.0f;
        const double log_n_eff_2 = std::max(1.0, std::log(N_eff + 2.0));
        for (int32_t s = 0; s < P; ++s) {
            int32_t tid = stage_r_tok[s];
            uint32_t df_t = (tid >= 0) ? dict.lookup_df(hash_tok_key(tid)) : 0U;
            double idf_raw = std::log(1.0 + (N_eff + 1.0) / (static_cast<double>(df_t) + 0.5));
            float idf_norm = static_cast<float>(std::min(1.0, idf_raw / log_n_eff_2));
            float h_exc = std::max(0.0f, static_cast<float>(stage_r_hnorm[s] / mean_h) - 1.0f);
            float k_exc = std::max(0.0f, static_cast<float>(stage_r_knorm[s] / mean_k) - 1.0f);
            float id_term = 0.0f;
            if (!cfg.enable_priority_decay) {
                id_term = !ids_nodate.empty() ? (1.25f * max_id_spec) : ((df_t <= 1U && sealed_pages_total >= 8) ? 1.8f : 0.0f);
            } else if (page_prio == LLAMA_NOESIS_PRIO_P0_USER) {
                id_term = std::max(2.00f, 1.25f * max_id_spec);
            } else if (page_prio == LLAMA_NOESIS_PRIO_P1_TERM) {
                id_term = std::max(1.35f, 1.25f * max_id_spec);
            } else if (!ids_nodate.empty() && page_prio != LLAMA_NOESIS_PRIO_P3_CASUAL) {
                id_term = 1.00f * max_id_spec;
            } else if (page_txt.empty() && df_t <= 1U && sealed_pages_total >= 8) {
                id_term = 1.8f; // synthetic token-only fallback
            }
            float raw_sal = id_term + idf_norm + 0.5f * std::min(2.0f, h_exc) + 0.25f * std::min(2.0f, k_exc);
            if (cfg.enable_priority_decay && page_prio == LLAMA_NOESIS_PRIO_P3_CASUAL) {
                raw_sal *= 0.35f;
            }
            tok_sal[s] = raw_sal;
            if (tok_sal[s] > max_sal) max_sal = tok_sal[s];
        }

        // Content-salience-weighted causal-centered hidden (raw scale for NeuralTopicGistEncoder + unit-norm for sem_iso)
        std::vector<float> sem_raw(D, 0.0f);
        std::vector<float> sem_p(D, 0.0f);
        float w_sum = 0.0f;
        for (int32_t s = 0; s < P; ++s) {
            float ws = std::max(0.15f, 0.15f + 0.35f * std::min(2.0f, tok_sal[s]));
            w_sum += ws;
            for (int32_t d = 0; d < D; ++d) sem_raw[d] += ws * stage_r_h[static_cast<size_t>(s) * D + d];
        }
        float snrm = 1e-12f;
        for (int32_t d = 0; d < D; ++d) {
            sem_raw[d] /= std::max(1e-6f, w_sum);
            snrm += sem_raw[d] * sem_raw[d];
        }
        float sinv = 1.0f / std::sqrt(snrm);
        for (int32_t d = 0; d < D; ++d) sem_p[d] = sem_raw[d] * sinv;

        std::vector<int32_t> ones(P, 1);
        int32_t dst_r = r_off + r_ptr;
        if (block_valid[dst_r]) promote_r_to_m(dst_r);

        quantize_and_store_block(
            dst_r, LLAMA_NOESIS_TIER_R, stage_r_k.data(), stage_r_v.data(), sem_p.data(),
            stage_r_pos.data(), ones.data(), tok_sal.data(), stage_r_tok.data(),
            page_id, page_id, LLAMA_NOESIS_STATE_ACTIVE, stage_r_text, nullptr, page_prio);
        update_sem_ctx(dst_r, last_r_blk);
        last_r_blk = dst_r;
        r_ptr = (r_ptr + 1) % n_r;
        if (r_cnt < n_r) r_cnt++;

        // Tier-D verbatim pinning (P3 Casual strictly bypassed; P0 User always pinned into dedicated D_P0!)
        bool pin_d = (n_d > 0) && (page_prio != LLAMA_NOESIS_PRIO_P3_CASUAL) && (
            (page_prio == LLAMA_NOESIS_PRIO_P0_USER) ||
            (is_def && (!ids_nodate.empty() || !c_stems.empty())) ||
            (max_rare_spec >= 1.00f && max_sal >= cfg.pin_salience_thresh) ||
            (max_rare_spec >= 1.40f) ||
            (is_rev && max_id_spec >= 0.70f) ||
            (page_txt.empty() && max_sal >= cfg.pin_salience_thresh + 0.40f)
        );
        int32_t reg_blk = dst_r;
        if (pin_d) {
            float eff_sp = std::max(max_rare_spec,
                (page_prio == LLAMA_NOESIS_PRIO_P0_USER) ? std::max(2.20f, max_id_spec)
                : (is_rev ? max_id_spec : (is_def ? std::max(1.50f, max_id_spec) : (max_sal * 0.4f))));
            int32_t dst_d = pick_tier_d_slot(eff_sp, page_prio);
            if (dst_d >= 0) {
                quantize_and_store_block(
                    dst_d, LLAMA_NOESIS_TIER_D, stage_r_k.data(), stage_r_v.data(), sem_p.data(),
                    stage_r_pos.data(), ones.data(), tok_sal.data(), stage_r_tok.data(),
                    page_id, page_id, LLAMA_NOESIS_STATE_ACTIVE, stage_r_text, nullptr, page_prio);
                std::memcpy(
                    sem_ctx.data() + static_cast<size_t>(dst_d) * D,
                    sem_ctx.data() + static_cast<size_t>(dst_r) * D,
                    static_cast<size_t>(D) * sizeof(float));
                int32_t dl = dst_d - d_off;
                dict.tier_d_spec[dl] = eff_sp;
                for (int32_t k = 0; k < kMaxTierDMeta; ++k) {
                    dict.tier_d_ents[static_cast<size_t>(dl) * kMaxTierDMeta + k] =
                        (k < static_cast<int32_t>(ids_nodate.size())) ? hash_str_key(ids_nodate[k].norm, 2) : 0ULL;
                }
                if (is_rev && !ids_nodate.empty()) {
                    // v2.4 Safe Auto Active Revision: Tier-D + All-Tier O(1) NL revision + conservative coarse propagation
                    std::unordered_set<int64_t> sup_ops;
                    for (int32_t od = 0; od < n_d; ++od) {
                        int32_t ogb = d_off + od;
                        if (od == dl || !block_valid[ogb] || block_state[ogb] == LLAMA_NOESIS_STATE_REVOKED) continue;
                        if (block_orig_page[ogb] >= page_id - 2) continue;
                        bool shared = false;
                        for (int32_t k1 = 0; k1 < std::min(kMaxTierDMeta, static_cast<int32_t>(ids_nodate.size())); ++k1) {
                            uint64_t h1 = dict.tier_d_ents[static_cast<size_t>(dl) * kMaxTierDMeta + k1];
                            if (h1 == 0ULL) continue;
                            for (int32_t k2 = 0; k2 < kMaxTierDMeta; ++k2) {
                                if (dict.tier_d_ents[static_cast<size_t>(od) * kMaxTierDMeta + k2] == h1) { shared = true; break; }
                            }
                            if (shared) break;
                        }
                        if (shared) {
                            block_state[ogb] = LLAMA_NOESIS_STATE_SUPERSEDED;
                            sup_ops.insert(block_orig_page[ogb]);
                        }
                    }
                    // All-tier O(1) revision check for unpinned Tier-R/M natural-language facts (<=4*16 postings)
                    std::unordered_set<std::string> rev_id_norms;
                    for (const auto & e : ids_nodate) rev_id_norms.insert(e.norm);
                    auto rev_stems = extract_content_stems(page_txt, rev_id_norms);
                    std::unordered_set<std::string> rev_stem_set(rev_stems.begin(), rev_stems.end());
                    if (!rev_stem_set.empty()) {
                        std::vector<BoundedDict::Posting> r_posts;
                        for (size_t ei = 0; ei < std::min<size_t>(4, ids_nodate.size()); ++ei) {
                            dict.query_postings(hash_str_key(ids_nodate[ei].norm, 2), block_gen.data(), block_state.data(), r_posts);
                            for (const auto & rp : r_posts) {
                                int32_t pb = rp.blk;
                                if (pb == dst_d || pb == dst_r || block_state[pb] != LLAMA_NOESIS_STATE_ACTIVE) continue;
                                int64_t bop0 = block_orig_page[pb], bop1 = block_orig_page_end[pb];
                                if (bop0 < 0 || bop0 != bop1 || bop0 >= page_id - 2 || sup_ops.count(bop0)) continue;
                                const char * ptxt = blk_text_ptr(pb);
                                if (!ptxt || ptxt[0] == '\0') continue;
                                auto pstems = extract_content_stems(std::string(ptxt), rev_id_norms);
                                bool attr_hit = false;
                                for (const auto & ps : pstems) {
                                    if (rev_stem_set.count(ps)) { attr_hit = true; break; }
                                }
                                if (attr_hit) {
                                    block_state[pb] = LLAMA_NOESIS_STATE_SUPERSEDED;
                                    sup_ops.insert(bop0);
                                }
                            }
                        }
                    }
                    // Propagate conservatively: matching single pages, and coarse blocks ONLY if ALL covered pages are superseded
                    if (!sup_ops.empty()) {
                        for (int32_t bi = 0; bi < n_tot; ++bi) {
                            if (bi == dst_d || !block_valid[bi] || block_state[bi] == LLAMA_NOESIS_STATE_REVOKED) continue;
                            int64_t bop0 = block_orig_page[bi], bop1 = block_orig_page_end[bi];
                            if (bop0 < 0 || bop0 >= page_id - 2) continue;
                            if (bop0 == bop1) {
                                if (sup_ops.count(bop0)) block_state[bi] = LLAMA_NOESIS_STATE_SUPERSEDED;
                            } else {
                                bool all_cov = true;
                                for (int64_t pk = bop0; pk <= bop1; ++pk) {
                                    if (!sup_ops.count(pk)) { all_cov = false; break; }
                                }
                                if (all_cov) block_state[bi] = LLAMA_NOESIS_STATE_SUPERSEDED;
                            }
                        }
                    }
                }
                reg_blk = dst_d;
            }
        }

        uint32_t reg_gen = block_gen[reg_blk];
        std::vector<std::pair<uint64_t, float>> ep_stems;
        // P3 Casual bypasses BoundedDict & Episode Gist completely (zero pollution at 500M!)
        if (!(cfg.enable_priority_decay && page_prio == LLAMA_NOESIS_PRIO_P3_CASUAL)) {
            const bool urgent_page = (page_prio == LLAMA_NOESIS_PRIO_P0_USER) || is_def || is_rev;
            for (size_t i = 0; i < std::min<size_t>(10, ids_all.size()); ++i) {
                uint64_t kh = hash_str_key(ids_all[i].norm, 2);
                bool passed_dk = id_sketch_info[i].first;
                uint32_t sfreq = id_sketch_info[i].second;
                bool allow_ev = !cfg.enable_priority_decay || urgent_page || (ids_all[i].spec >= 1.25f) || passed_dk;
                uint8_t kcls = (page_prio == LLAMA_NOESIS_PRIO_P0_USER) ? LLAMA_NOESIS_PRIO_P0_USER
                             : ((ids_all[i].spec >= 1.25f || is_def || passed_dk) ? LLAMA_NOESIS_PRIO_P1_TERM : page_prio);
                dict.register_posting(kh, reg_blk, reg_gen, block_gen.data(), 1, ids_all[i].spec,
                                      LLAMA_NOESIS_STATE_ACTIVE, true, kcls, allow_ev, sfreq);
                size_t dash = ids_all[i].norm.find('-');
                if (dash != std::string::npos) {
                    size_t p0 = 0;
                    while (p0 < ids_all[i].norm.size()) {
                        size_t d1 = ids_all[i].norm.find('-', p0);
                        std::string part = (d1 == std::string::npos) ? ids_all[i].norm.substr(p0) : ids_all[i].norm.substr(p0, d1 - p0);
                        if (part.size() >= 3) {
                            dict.register_posting(hash_str_key(part, 2), reg_blk, reg_gen, block_gen.data(), 1,
                                                  ids_all[i].spec * 0.85f, LLAMA_NOESIS_STATE_ACTIVE, true, kcls, allow_ev, sfreq);
                        }
                        if (d1 == std::string::npos) break;
                        p0 = d1 + 1;
                    }
                }
            }
            for (int32_t s = 0; s < P; ++s) {
                int32_t tid = stage_r_tok[s];
                if (tid < 0) continue;
                uint64_t tkh = hash_tok_key(tid);
                uint32_t test = 1U;
                bool tpass = sketch.touch(tkh, test);
                bool allow_ev = !cfg.enable_priority_decay || urgent_page || tpass;
                dict.register_posting(tkh, reg_blk, reg_gen, block_gen.data(), 1,
                                      std::min(1.5f, std::max(0.35f, tok_sal[s] * 0.5f)),
                                      LLAMA_NOESIS_STATE_ACTIVE, true, page_prio, allow_ev, test);
            }

            // Register lowercase content stems (namespace=3, spec=0.40 -> never triggers Tier-D pin!)
            for (size_t i = 0; i < std::min<size_t>(8, ids_nodate.size()); ++i) {
                uint64_t sh = hash_str_key(ids_nodate[i].norm, 2);
                uint32_t dfe = dict.lookup_df(sh);
                float idfe = static_cast<float>(std::log(1.0 + (N_eff + 1.0) / (static_cast<double>(dfe) + 0.5)));
                ep_stems.emplace_back(sh, ids_nodate[i].spec * idfe);
            }
            for (size_t i = 0; i < std::min<size_t>(12, c_stems.size()); ++i) {
                uint64_t csh = hash_str_key(c_stems[i], 3);
                bool spass = stem_sketch_info[i].first;
                uint32_t sfreq = stem_sketch_info[i].second;
                bool allow_ev = !cfg.enable_priority_decay || urgent_page || spass;
                uint8_t scls = (page_prio == LLAMA_NOESIS_PRIO_P0_USER) ? LLAMA_NOESIS_PRIO_P0_USER
                             : ((is_def || (spass && sfreq >= 3U)) ? LLAMA_NOESIS_PRIO_P1_TERM : page_prio);
                dict.register_posting(csh, reg_blk, reg_gen, block_gen.data(), 1, 0.40f,
                                      LLAMA_NOESIS_STATE_ACTIVE, true, scls, allow_ev, sfreq);
                uint32_t dfc = dict.lookup_df(csh);
                float idfc = static_cast<float>(std::log(1.0 + (N_eff + 1.0) / (static_cast<double>(dfc) + 0.5)));
                ep_stems.emplace_back(csh, 0.70f * idfc);
            }
        }

        // Update Compact Episode / Topic-Direction Gist Bank (strictly O(1), chunk-size invariant; P3 casual bypassed!)
        if (cfg.enable_episode_gist && n_ep > 0 && !(cfg.enable_priority_decay && page_prio == LLAMA_NOESIS_PRIO_P3_CASUAL)) {
            project_gist_vec(sem_raw.data(), tmp_gist_p.data());
            const float * g_page = tmp_gist_p.data();
            bool has_struct_bnd = (page_txt.find("[Session") != std::string::npos || page_txt.find("\n\n") != std::string::npos);
            bool need_new = (ep_cur < 0 || !ep_valid[ep_cur]);
            if (!need_new) {
                bool contiguous = (ep_p1[ep_cur] + 1 == page_id);
                bool too_long = (ep_pcnt[ep_cur] >= cfg.episode_max_pages);
                if (!contiguous || too_long || (has_struct_bnd && ep_pcnt[ep_cur] >= 2)) {
                    need_new = true;
                } else if (ep_pcnt[ep_cur] >= 3) {
                    const float * cg = ep_gist.data() + static_cast<size_t>(ep_cur) * ep_d;
                    float cos_s = 0.0f;
                    for (int32_t d = 0; d < ep_d; ++d) cos_s += cg[d] * g_page[d];
                    if (cos_s < cfg.episode_shift_cos) need_new = true;
                }
            }
            float avg_sal = 0.0f;
            for (int32_t s = 0; s < P; ++s) avg_sal += tok_sal[s];
            avg_sal /= static_cast<float>(P);
            float wp = std::max(0.25f, avg_sal);

            if (need_new) {
                int32_t slot = 0;
                if (ep_cnt < n_ep) {
                    slot = ep_ptr;
                    ep_ptr = (ep_ptr + 1) % n_ep;
                    ep_cnt++;
                } else {
                    float min_pr = 1e30f;
                    const double tau = std::max(1.0, static_cast<double>(cfg.decay_tau_pages));
                    for (int32_t e = 0; e < n_ep; ++e) {
                        if (e == ep_cur) continue;
                        float base_e = (ep_sal_sum[e] / std::max(1, ep_pcnt[e])) + 0.6f * std::log1p(static_cast<float>(ep_hits[e]));
                        float pr = base_e;
                        if (cfg.enable_priority_decay) {
                            double age_e = static_cast<double>(std::max<int64_t>(0, page_id - ep_p1[e]));
                            pr = base_e + class_base_bonus(ep_prio[e]) - class_beta(ep_prio[e]) * static_cast<float>(std::log1p(age_e / tau));
                        }
                        if (pr < min_pr) { min_pr = pr; slot = e; }
                    }
                }
                ep_cur = slot;
                ep_created_total++;
                ep_valid[slot] = 1;
                ep_prio[slot] = page_prio;
                ep_p0[slot] = page_id;
                ep_p1[slot] = page_id;
                ep_hdr_p[slot] = page_id;
                ep_pcnt[slot] = 1;
                ep_sal_sum[slot] = avg_sal;
                ep_hits[slot] = 0U;
                std::fill_n(ep_stem_h.data() + static_cast<size_t>(slot) * kEpStems, kEpStems, 0ULL);
                std::fill_n(ep_stem_w.data() + static_cast<size_t>(slot) * kEpStems, kEpStems, 0.0f);
                std::fill_n(ep_date_h.data() + static_cast<size_t>(slot) * kEpDates, kEpDates, 0ULL);
                for (int32_t d = 0; d < ep_d; ++d) {
                    ep_cur_sum[d] = g_page[d] * wp;
                    ep_gist[static_cast<size_t>(slot) * ep_d + d] = g_page[d];
                    ep_head[static_cast<size_t>(slot) * ep_d + d] = g_page[d];
                    ep_tail[static_cast<size_t>(slot) * ep_d + d] = g_page[d];
                    ep_dir[static_cast<size_t>(slot) * ep_d + d]  = 0.0f;
                }
            } else {
                int32_t slot = ep_cur;
                ep_p1[slot] = page_id;
                ep_pcnt[slot]++;
                ep_sal_sum[slot] += avg_sal;
                if (page_prio < ep_prio[slot]) ep_prio[slot] = page_prio;
                float gn = 1e-12f, tn = 1e-12f;
                float * gp = ep_gist.data() + static_cast<size_t>(slot) * ep_d;
                float * hp = ep_head.data() + static_cast<size_t>(slot) * ep_d;
                float * tp = ep_tail.data() + static_cast<size_t>(slot) * ep_d;
                float * dp = ep_dir.data()  + static_cast<size_t>(slot) * ep_d;
                for (int32_t d = 0; d < ep_d; ++d) {
                    ep_cur_sum[d] += g_page[d] * wp;
                    gn += ep_cur_sum[d] * ep_cur_sum[d];
                    tp[d] = 0.55f * tp[d] + 0.45f * g_page[d];
                    tn += tp[d] * tp[d];
                }
                float ginv = 1.0f / std::sqrt(gn), tinv = 1.0f / std::sqrt(tn);
                float dn = 1e-12f;
                for (int32_t d = 0; d < ep_d; ++d) {
                    gp[d] = ep_cur_sum[d] * ginv;
                    tp[d] *= tinv;
                    dp[d] = tp[d] - hp[d];
                    dn += dp[d] * dp[d];
                }
                if (dn > 1e-8f) {
                    float dinv = 1.0f / std::sqrt(dn);
                    for (int32_t d = 0; d < ep_d; ++d) dp[d] *= dinv;
                }
            }
            // Insert top stems into current episode sketch
            uint64_t * rh = ep_stem_h.data() + static_cast<size_t>(ep_cur) * kEpStems;
            float    * rw = ep_stem_w.data() + static_cast<size_t>(ep_cur) * kEpStems;
            for (const auto & st : ep_stems) {
                int32_t empty_k = -1, min_k = 0;
                float min_w = rw[0];
                bool found = false;
                for (int32_t k = 0; k < kEpStems; ++k) {
                    if (rh[k] == st.first) { rw[k] = std::max(rw[k], st.second); found = true; break; }
                    if (rh[k] == 0ULL && empty_k < 0) empty_k = k;
                    if (rw[k] < min_w) { min_w = rw[k]; min_k = k; }
                }
                if (!found) {
                    if (empty_k >= 0) { rh[empty_k] = st.first; rw[empty_k] = st.second; }
                    else if (st.second > min_w) { rh[min_k] = st.first; rw[min_k] = st.second; }
                }
            }
        }
        stage_r_text[0] = '\0';
        stage_r_prio_hint = LLAMA_NOESIS_PRIO_AUTO;
    }
};

extern "C" {

llama_noesis_halo_config llama_noesis_halo_default_config(void) {
    llama_noesis_halo_config c{};
    c.window_size = 1024;
    c.sink_size = 4;
    c.system_prefix_slots = 0;
    c.recall_slots = 512;
    c.page_size = 16;
    c.n_recent_blocks = 256;
    c.n_mid_blocks = 512;
    c.n_long_blocks = 1024;
    c.n_dict_blocks = 256;
    c.mid_anchors = 6;
    c.long_anchors = 4;
    c.dict_max_keys = 16384;
    c.dict_max_postings = 16;
    c.pin_salience_thresh = 2.10f;
    c.n_episodes = 256;
    c.enable_episode_gist = true;
    c.episode_max_pages = 12;
    c.episode_shift_cos = 0.30f;
    c.gamma_prev = 0.25f;
    c.gamma_next = 0.15f;
    c.alpha_soft_id = 0.18f;
    c.beta_superseded = 0.35f;
    c.tau_rel = 0.18f;
    c.tau_swap = -0.15f;
    c.tau_alt = 0.35f;
    c.tau_peak_delta5 = 0.18f;
    c.tau_peak_conf = 0.45f;
    c.k_blk_peaked = 8;
    c.k_blk_flat = 24;
    c.eta_time_flat = 0.28f;
    c.enable_log_mult_bias = true;
    c.enable_phase_aligned_coarsening = true;
    c.rope_interleaved = false;
    c.rephase_recall_beyond = 16384;
    // Unbounded Context (500M -> inf) Stationary Statistics, Tier-XL & ACT-R Priority Decay
    c.n_xl_blocks = 512;
    c.xl_anchors = 2;
    c.idf_window_pages = 16384;
    c.dk_reset_pages = 8192;
    c.ema_warmup_tokens = 65536;
    c.decay_tau_pages = 256.0f;
    c.beta_decay_p0 = 0.02f;
    c.beta_decay_p1 = 0.07f;
    c.beta_decay_p2 = 0.20f;
    c.beta_decay_p3 = 0.45f;
    c.hit_decay_pages = 65536.0f;
    c.enable_priority_decay = true;
    return c;
}

int32_t llama_noesis_halo_effective_sink_size(const llama_noesis_halo_config * cfg) {
    if (!cfg) return 4;
    int32_t pref = std::min<int32_t>(128, std::max<int32_t>(0, cfg->system_prefix_slots));
    return std::max<int32_t>(cfg->sink_size, pref);
}

llama_noesis_halo_ctx * llama_noesis_halo_init(
        const llama_noesis_halo_config * cfg_in,
        int32_t n_global_layers,
        int32_t n_kv_heads,
        int32_t head_dim,
        int32_t hidden_size,
        const float * inv_freq,
        int32_t rotary_dim) {
    auto * ctx = new llama_noesis_halo_ctx();
    ctx->cfg = cfg_in ? *cfg_in : llama_noesis_halo_default_config();
    ctx->L_g = std::max(1, n_global_layers);
    ctx->Hkv = std::max(1, n_kv_heads);
    ctx->Dh  = std::max(1, head_dim);
    ctx->D   = std::max(1, hidden_size);
    ctx->P   = std::max(4, ctx->cfg.page_size);

    ctx->n_r  = std::max(4, ctx->cfg.n_recent_blocks);
    ctx->n_m  = std::max(4, ctx->cfg.n_mid_blocks);
    ctx->n_l  = std::max(4, ctx->cfg.n_long_blocks);
    ctx->n_xl = std::max(0, ctx->cfg.n_xl_blocks);
    ctx->n_d  = std::max(0, ctx->cfg.n_dict_blocks);
    ctx->n_d_p0 = ctx->n_d / 2;
    ctx->n_d_p1 = ctx->n_d - ctx->n_d_p0;
    ctx->n_tot  = ctx->n_r + ctx->n_m + ctx->n_l + ctx->n_xl + ctx->n_d;
    ctx->r_off  = 0;
    ctx->m_off  = ctx->n_r;
    ctx->l_off  = ctx->m_off + ctx->n_m;
    ctx->xl_off = ctx->l_off + ctx->n_l;
    ctx->d_off  = ctx->xl_off + ctx->n_xl;

    if (inv_freq && rotary_dim > 0) {
        ctx->rotary_dim = std::min(rotary_dim, ctx->Dh);
        ctx->inv_freq.assign(inv_freq, inv_freq + ctx->rotary_dim / 2);
        ctx->inv_freq_f64.resize(ctx->inv_freq.size());
        for (size_t j = 0; j < ctx->inv_freq.size(); ++j) {
            ctx->inv_freq_f64[j] = static_cast<double>(ctx->inv_freq[j]);
        }
    }

    size_t kv_elems = static_cast<size_t>(ctx->L_g) * ctx->Hkv * ctx->n_tot * ctx->P * ctx->Dh;
    size_t ks_elems = static_cast<size_t>(ctx->L_g) * ctx->Hkv * ctx->n_tot * ctx->Dh;
    size_t vs_elems = static_cast<size_t>(ctx->L_g) * ctx->Hkv * ctx->n_tot * ctx->P;
    ctx->k_q.assign(kv_elems, 0);
    ctx->k_s.assign(ks_elems, 1.0f);
    ctx->k_zp.assign(ks_elems, 0.0f);
    ctx->v_q.assign(kv_elems, 0);
    ctx->v_s.assign(vs_elems, 1.0f);
    ctx->v_zp.assign(vs_elems, 0.0f);
    ctx->p_kmin.assign(ks_elems, 0.0f);
    ctx->p_kmax.assign(ks_elems, 0.0f);

    ctx->sem_iso.assign(static_cast<size_t>(ctx->n_tot) * ctx->D, 0.0f);
    ctx->sem_ctx.assign(static_cast<size_t>(ctx->n_tot) * ctx->D, 0.0f);

    size_t sl_elems = static_cast<size_t>(ctx->n_tot) * ctx->P;
    ctx->slot_pos.assign(sl_elems, -1);
    ctx->slot_mult.assign(sl_elems, 1);
    ctx->slot_log_m.assign(sl_elems, 0.0f);
    ctx->slot_sal.assign(sl_elems, 0.0f);
    ctx->slot_tok.assign(sl_elems, -1);

    ctx->block_valid.assign(ctx->n_tot, 0);
    ctx->block_tier.assign(ctx->n_tot, 0);
    ctx->block_state.assign(ctx->n_tot, LLAMA_NOESIS_STATE_EMPTY);
    ctx->block_prio.assign(ctx->n_tot, LLAMA_NOESIS_PRIO_P2_NORMAL);
    ctx->block_gen.assign(ctx->n_tot, 0U);
    ctx->block_sal.assign(ctx->n_tot, 0.0f);
    ctx->block_hits.assign(ctx->n_tot, 0U);
    ctx->block_hits_dec.assign(ctx->n_tot, 0.0f);
    ctx->block_last_hit_page.assign(ctx->n_tot, 0);
    ctx->block_span0.assign(ctx->n_tot, -1);
    ctx->block_span1.assign(ctx->n_tot, -1);
    ctx->block_orig_page.assign(ctx->n_tot, -1);
    ctx->block_orig_page_end.assign(ctx->n_tot, -1);
    ctx->block_log_m_max.assign(ctx->n_tot, 0.0f);
    ctx->block_text.assign(static_cast<size_t>(ctx->n_tot) * kTextCapPerBlock, '\0');

    size_t st_kv = static_cast<size_t>(ctx->L_g) * ctx->Hkv * ctx->P * ctx->Dh;
    ctx->stage_r_k.assign(st_kv, 0.0f);
    ctx->stage_r_v.assign(st_kv, 0.0f);
    ctx->stage_r_h.assign(static_cast<size_t>(ctx->P) * ctx->D, 0.0f);
    ctx->stage_r_hnorm.assign(ctx->P, 0.0f);
    ctx->stage_r_knorm.assign(ctx->P, 0.0f);
    ctx->stage_r_pos.assign(ctx->P, -1);
    ctx->stage_r_tok.assign(ctx->P, -1);
    ctx->stage_r_text[0] = '\0';
    ctx->stage_r_prio_hint = LLAMA_NOESIS_PRIO_AUTO;

    for (int i = 0; i < 4; ++i) {
        auto init_stage = [&](llama_noesis_halo_ctx::StageBlock & sb) {
            sb.k.assign(st_kv, 0.0f);
            sb.v.assign(st_kv, 0.0f);
            sb.sem.assign(ctx->D, 0.0f);
            sb.pos.assign(ctx->P, -1);
            sb.mult.assign(ctx->P, 1);
            sb.sal.assign(ctx->P, 0.0f);
            sb.tok.assign(ctx->P, -1);
            sb.prio = LLAMA_NOESIS_PRIO_P2_NORMAL;
            sb.text[0] = '\0';
        };
        init_stage(ctx->stage_m[i]);
        init_stage(ctx->stage_l[i]);
        init_stage(ctx->stage_xl[i]);
    }

    ctx->sem_mean.assign(ctx->D, 0.0);
    ctx->turn_topic_ema.assign(ctx->D, 0.0f);
    std::fill(std::begin(ctx->prev_turn_blocks), std::end(ctx->prev_turn_blocks), -1);
    std::fill(std::begin(ctx->prev_turn_gens), std::end(ctx->prev_turn_gens), 0U);

    ctx->dict.init(ctx->cfg.dict_max_keys, ctx->cfg.dict_max_postings, std::max(1, ctx->n_d));
    ctx->sketch.init();
    ctx->n_ep = std::max(8, ctx->cfg.n_episodes);
    ctx->ep_d = ctx->D;
    ctx->ep_gist.assign(static_cast<size_t>(ctx->n_ep) * ctx->ep_d, 0.0f);
    ctx->ep_dir.assign(static_cast<size_t>(ctx->n_ep) * ctx->ep_d, 0.0f);
    ctx->ep_head.assign(static_cast<size_t>(ctx->n_ep) * ctx->ep_d, 0.0f);
    ctx->ep_tail.assign(static_cast<size_t>(ctx->n_ep) * ctx->ep_d, 0.0f);
    ctx->ep_cur_sum.assign(ctx->ep_d, 0.0f);
    ctx->tmp_gist_p.assign(ctx->ep_d, 0.0f);
    ctx->tmp_q_raw.assign(ctx->D, 0.0f);
    ctx->tmp_q_gist.assign(ctx->ep_d, 0.0f);
    ctx->ep_valid.assign(ctx->n_ep, 0);
    ctx->ep_prio.assign(ctx->n_ep, LLAMA_NOESIS_PRIO_P2_NORMAL);
    ctx->ep_p0.assign(ctx->n_ep, -1);
    ctx->ep_p1.assign(ctx->n_ep, -1);
    ctx->ep_hdr_p.assign(ctx->n_ep, -1);
    ctx->ep_pcnt.assign(ctx->n_ep, 0);
    ctx->ep_sal_sum.assign(ctx->n_ep, 0.0f);
    ctx->ep_hits.assign(ctx->n_ep, 0U);
    ctx->ep_stem_h.assign(static_cast<size_t>(ctx->n_ep) * llama_noesis_halo_ctx::kEpStems, 0ULL);
    ctx->ep_stem_w.assign(static_cast<size_t>(ctx->n_ep) * llama_noesis_halo_ctx::kEpStems, 0.0f);
    ctx->ep_date_h.assign(static_cast<size_t>(ctx->n_ep) * llama_noesis_halo_ctx::kEpDates, 0ULL);
    ctx->tmp_ep_blk_sc.assign(ctx->n_tot, 0.0f);
    ctx->tmp_ep_blk_id.assign(ctx->n_tot, -1);
    ctx->tmp_sem_sims.assign(ctx->n_tot, 0.0f);
    ctx->tmp_sem_z.assign(ctx->n_tot, 0.0f);
    ctx->tmp_quest_z.assign(ctx->n_tot, 0.0f);
    ctx->tmp_q_cen.assign(ctx->D, 0.0f);
    return ctx;
}

void llama_noesis_halo_free(llama_noesis_halo_ctx * ctx) {
    delete ctx;
}

void llama_noesis_halo_reset_turn_state(llama_noesis_halo_ctx * ctx) {
    if (!ctx) return;
    ctx->turn_idx = 0;
    ctx->turn_topic_active = false;
    std::fill(ctx->turn_topic_ema.begin(), ctx->turn_topic_ema.end(), 0.0f);
    std::fill(std::begin(ctx->prev_turn_blocks), std::end(ctx->prev_turn_blocks), -1);
    std::fill(std::begin(ctx->prev_turn_gens), std::end(ctx->prev_turn_gens), 0U);
    ctx->prev_turn_n = 0;
}

void llama_noesis_halo_reset(llama_noesis_halo_ctx * ctx) {
    if (!ctx) return;
    std::fill(ctx->block_valid.begin(), ctx->block_valid.end(), static_cast<uint8_t>(0));
    std::fill(ctx->block_state.begin(), ctx->block_state.end(), static_cast<uint8_t>(LLAMA_NOESIS_STATE_EMPTY));
    std::fill(ctx->block_prio.begin(), ctx->block_prio.end(), static_cast<uint8_t>(LLAMA_NOESIS_PRIO_P2_NORMAL));
    std::fill(ctx->block_gen.begin(), ctx->block_gen.end(), 0U);
    std::fill(ctx->block_hits.begin(), ctx->block_hits.end(), 0U);
    std::fill(ctx->block_hits_dec.begin(), ctx->block_hits_dec.end(), 0.0f);
    std::fill(ctx->block_last_hit_page.begin(), ctx->block_last_hit_page.end(), 0);
    std::fill(ctx->block_text.begin(), ctx->block_text.end(), '\0');
    ctx->stage_r_len = 0;
    ctx->stage_m_len = 0;
    ctx->stage_l_len = 0;
    ctx->stage_xl_len = 0;
    ctx->stage_r_text[0] = '\0';
    ctx->stage_r_prio_hint = LLAMA_NOESIS_PRIO_AUTO;
    ctx->r_ptr = ctx->r_cnt = 0; ctx->last_r_blk = -1;
    ctx->m_ptr = ctx->m_cnt = 0; ctx->last_m_blk = -1;
    ctx->l_ptr = ctx->l_cnt = 0; ctx->last_l_blk = -1;
    ctx->xl_cnt = ctx->d_cnt = ctx->d_p0_cnt = ctx->d_p1_cnt = 0;
    ctx->committed_evicted_tokens = 0;
    ctx->sealed_pages_total = 0;
    ctx->p0_pages_total = ctx->p1_pages_total = ctx->p3_pages_total = 0;
    ctx->n_eff_pages = 0.0;
    ctx->hnorm_mean = ctx->knorm_mean = 0.0;
    ctx->norm_cnt = 0;
    std::fill(ctx->sem_mean.begin(), ctx->sem_mean.end(), 0.0);
    ctx->sem_seen_total = 0;
    ctx->dict.reset();
    ctx->sketch.reset();
    ctx->ep_cur = -1; ctx->ep_ptr = 0; ctx->ep_cnt = 0; ctx->ep_created_total = 0;
    std::fill(ctx->ep_valid.begin(), ctx->ep_valid.end(), static_cast<uint8_t>(0));
    std::fill(ctx->ep_prio.begin(), ctx->ep_prio.end(), static_cast<uint8_t>(LLAMA_NOESIS_PRIO_P2_NORMAL));
    std::fill(ctx->ep_p0.begin(), ctx->ep_p0.end(), -1);
    std::fill(ctx->ep_p1.begin(), ctx->ep_p1.end(), -1);
    std::fill(ctx->ep_hdr_p.begin(), ctx->ep_hdr_p.end(), -1);
    std::fill(ctx->ep_pcnt.begin(), ctx->ep_pcnt.end(), 0);
    std::fill(ctx->ep_hits.begin(), ctx->ep_hits.end(), 0U);
    std::fill(ctx->ep_stem_h.begin(), ctx->ep_stem_h.end(), 0ULL);
    std::fill(ctx->ep_stem_w.begin(), ctx->ep_stem_w.end(), 0.0f);
    llama_noesis_halo_reset_turn_state(ctx);
}

void llama_noesis_halo_set_rope_freq_base(
        llama_noesis_halo_ctx * ctx,
        double freq_base) {
    if (!ctx || freq_base <= 0.0 || ctx->rotary_dim <= 0) return;
    ctx->rope_freq_base = freq_base;
    const int32_t half = ctx->rotary_dim / 2;
    const double log2_theta_scale = -2.0 * std::log2(freq_base) / static_cast<double>(ctx->rotary_dim);
    ctx->inv_freq_f64.resize(static_cast<size_t>(half));
    ctx->inv_freq.resize(static_cast<size_t>(half));
    for (int32_t j = 0; j < half; ++j) {
        double f = std::exp2(static_cast<double>(j) * log2_theta_scale);
        ctx->inv_freq_f64[j] = f;
        ctx->inv_freq[j] = static_cast<float>(f);
    }
}

void llama_noesis_halo_rotate_k_f32(
        const llama_noesis_halo_ctx * ctx,
        float * k,
        int32_t n_slots,
        int64_t delta_pos) {
    if (!ctx || !k || n_slots <= 0 || delta_pos == 0 || ctx->inv_freq_f64.empty() || ctx->rotary_dim <= 0) return;
    for (int32_t s = 0; s < n_slots; ++s) {
        rotate_key_fp64(k + static_cast<size_t>(s) * ctx->Dh, ctx->Dh, ctx->rotary_dim,
                        ctx->inv_freq_f64.data(), delta_pos, ctx->cfg.rope_interleaved);
    }
}

void llama_noesis_halo_ingest_evicted_ex(
        llama_noesis_halo_ctx * ctx,
        const float * k_ev,
        const float * v_ev,
        const float * h_ev,
        const int32_t * tok_ids,
        int32_t n_ev,
        int64_t start_pos,
        const char * utf8_text,
        uint8_t priority_hint) {
    if (!ctx || n_ev <= 0) return;
    const int32_t P = ctx->P, Dh = ctx->Dh, D = ctx->D, L_g = ctx->L_g, Hkv = ctx->Hkv;

    if (priority_hint <= LLAMA_NOESIS_PRIO_P3_CASUAL) {
        if (ctx->stage_r_prio_hint == LLAMA_NOESIS_PRIO_AUTO || priority_hint < ctx->stage_r_prio_hint) {
            ctx->stage_r_prio_hint = priority_hint;
        }
    }

    const size_t utf8_len = (utf8_text && utf8_text[0] != '\0') ? std::strlen(utf8_text) : 0;
    const bool single_page_call = (ctx->stage_r_len + n_ev <= P);
    if (utf8_len > 0 && single_page_call) {
        size_t cur_l = std::strlen(ctx->stage_r_text);
        if (cur_l + 2 < static_cast<size_t>(kTextCapPerBlock)) {
            if (cur_l > 0) { ctx->stage_r_text[cur_l++] = ' '; ctx->stage_r_text[cur_l] = '\0'; }
            std::strncat(ctx->stage_r_text, utf8_text, static_cast<size_t>(kTextCapPerBlock - 1) - cur_l);
        }
    }
    int32_t page_span_start = 0;

    const int64_t ema_warm = static_cast<int64_t>(std::max(1, ctx->cfg.ema_warmup_tokens));
    const double ema_alpha_floor = 1.0 / static_cast<double>(ema_warm);

    for (int32_t i = 0; i < n_ev; ++i) {
        // Compute causal-centered hidden + norms (Welford <= ema_warmup_tokens, stationary EMA beyond -> zero fossilization!)
        const float * hi = h_ev + static_cast<size_t>(i) * D;
        ctx->sem_seen_total++;
        const double alpha_s = (ctx->sem_seen_total <= ema_warm)
            ? (1.0 / static_cast<double>(ctx->sem_seen_total))
            : ema_alpha_floor;
        double h_sq = 0.0;
        int32_t si = ctx->stage_r_len;
        float * hd = ctx->stage_r_h.data() + static_cast<size_t>(si) * D;
        for (int32_t d = 0; d < D; ++d) {
            ctx->sem_mean[d] += alpha_s * (static_cast<double>(hi[d]) - ctx->sem_mean[d]);
            float cen = hi[d] - static_cast<float>(ctx->sem_mean[d]);
            hd[d] = cen;
            h_sq += static_cast<double>(cen) * static_cast<double>(cen);
        }
        double h_nrm = std::sqrt(h_sq);

        double k_nrm_sum = 0.0;
        for (int32_t li = 0; li < L_g; ++li) {
            for (int32_t h = 0; h < Hkv; ++h) {
                const float * ks = k_ev + ((static_cast<size_t>(li) * Hkv + h) * n_ev + i) * Dh;
                const float * vs = v_ev + ((static_cast<size_t>(li) * Hkv + h) * n_ev + i) * Dh;
                float * kd = ctx->stage_r_k.data() + ((static_cast<size_t>(li) * Hkv + h) * P + si) * Dh;
                float * vd = ctx->stage_r_v.data() + ((static_cast<size_t>(li) * Hkv + h) * P + si) * Dh;
                double sq = 0.0;
                for (int32_t d = 0; d < Dh; ++d) {
                    kd[d] = ks[d];
                    vd[d] = vs[d];
                    sq += static_cast<double>(ks[d]) * static_cast<double>(ks[d]);
                }
                k_nrm_sum += std::sqrt(sq);
            }
        }
        double k_nrm = k_nrm_sum / static_cast<double>(L_g * Hkv);
        ctx->norm_cnt++;
        const double alpha_n = (ctx->norm_cnt <= ema_warm)
            ? (1.0 / static_cast<double>(ctx->norm_cnt))
            : ema_alpha_floor;
        ctx->hnorm_mean += alpha_n * (h_nrm - ctx->hnorm_mean);
        ctx->knorm_mean += alpha_n * (k_nrm - ctx->knorm_mean);

        ctx->stage_r_hnorm[si] = static_cast<float>(h_nrm);
        ctx->stage_r_knorm[si] = static_cast<float>(k_nrm);
        ctx->stage_r_pos[si]   = start_pos + i;
        ctx->stage_r_tok[si]   = tok_ids ? tok_ids[i] : -1;
        ctx->stage_r_len++;
        ctx->committed_evicted_tokens++;

        if (ctx->stage_r_len == P) {
            if (utf8_len > 0 && !single_page_call) {
                size_t b0 = (static_cast<size_t>(page_span_start) * utf8_len) / static_cast<size_t>(n_ev);
                size_t b1 = (static_cast<size_t>(i + 1) * utf8_len) / static_cast<size_t>(n_ev);
                while (b0 < utf8_len && (static_cast<unsigned char>(utf8_text[b0]) & 0xC0) == 0x80) b0++;
                while (b1 < utf8_len && (static_cast<unsigned char>(utf8_text[b1]) & 0xC0) == 0x80) b1++;
                if (b1 > b0) {
                    size_t cur_l = std::strlen(ctx->stage_r_text);
                    if (cur_l + 2 < static_cast<size_t>(kTextCapPerBlock)) {
                        if (cur_l > 0) { ctx->stage_r_text[cur_l++] = ' '; ctx->stage_r_text[cur_l] = '\0'; }
                        size_t take = std::min(b1 - b0, static_cast<size_t>(kTextCapPerBlock - 1) - cur_l);
                        std::memcpy(ctx->stage_r_text + cur_l, utf8_text + b0, take);
                        ctx->stage_r_text[cur_l + take] = '\0';
                    }
                }
                page_span_start = i + 1;
            }
            ctx->seal_stage_r_page();
            ctx->stage_r_len = 0;
        }
    }
}

void llama_noesis_halo_ingest_evicted(
        llama_noesis_halo_ctx * ctx,
        const float * k_ev,
        const float * v_ev,
        const float * h_ev,
        const int32_t * tok_ids,
        int32_t n_ev,
        int64_t start_pos,
        const char * utf8_text) {
    llama_noesis_halo_ingest_evicted_ex(
        ctx, k_ev, v_ev, h_ev, tok_ids, n_ev, start_pos, utf8_text, LLAMA_NOESIS_PRIO_AUTO);
}

void llama_noesis_halo_route_turn(
        llama_noesis_halo_ctx * ctx,
        const int32_t * query_tokens,
        int32_t n_query_tokens,
        int64_t t0,
        const char * query_text,
        const float * query_hidden,
        const float * query_q,
        bool commit_turn_state,
        llama_noesis_halo_route_result * out_res) {
    if (!ctx || !out_res) return;
    auto t_start = std::chrono::steady_clock::now();
    std::memset(out_res, 0, sizeof(*out_res));

    std::vector<int32_t> elig;
    elig.reserve(ctx->n_tot);
    for (int32_t b = 0; b < ctx->n_tot; ++b) {
        if (ctx->block_valid[b] && ctx->block_state[b] != LLAMA_NOESIS_STATE_REVOKED) elig.push_back(b);
    }
    if (elig.empty()) {
        out_res->regime = LLAMA_NOESIS_REGIME_CSR;
        out_res->k_slots_cap = ctx->cfg.recall_slots;
        out_res->forced_max_frac = 1.0f;
        return;
    }

    std::string q_txt = query_text ? std::string(query_text) : std::string();
    auto q_ids = extract_identifiers(q_txt, true);
    auto q_all = extract_identifiers(q_txt, false);
    auto q_titled = extract_titled_pairs(q_txt);
    bool has_code_id = false;
    for (const auto & e : q_ids) if (e.spec >= 1.25f) has_code_id = true;
    const bool has_explicit_followup = !q_txt.empty() && has_explicit_turn_ref(q_txt);
    bool is_followup = (!has_code_id) && !q_txt.empty() && has_anaphora_followup(q_txt);
    bool hist_q = is_history_query(q_txt);
    float eff_beta_sup = hist_q ? 0.0f : ctx->cfg.beta_superseded;
    float N_pages = static_cast<float>(std::max(1.0, ctx->n_eff_pages));

    auto tier_rank_pref = [](uint8_t t) -> int {
        if (t == LLAMA_NOESIS_TIER_D)  return 0;
        if (t == LLAMA_NOESIS_TIER_R)  return 1;
        if (t == LLAMA_NOESIS_TIER_M)  return 2;
        if (t == LLAMA_NOESIS_TIER_L)  return 3;
        return 4;
    };
    std::unordered_map<int64_t, int32_t> elig_page_to_blk;
    elig_page_to_blk.reserve(elig.size() * 2 + 16);
    for (int32_t b : elig) {
        int64_t op0 = ctx->block_orig_page[b];
        int64_t op1 = ctx->block_orig_page_end[b];
        if (op0 == op1 && op0 >= 0) {
            auto it = elig_page_to_blk.find(op0);
            if (it == elig_page_to_blk.end() || tier_rank_pref(ctx->block_tier[b]) < tier_rank_pref(ctx->block_tier[it->second])) {
                elig_page_to_blk[op0] = b;
            }
        }
    }
    auto decode_window_text = [&](int32_t b) -> std::string {
        int64_t op0 = ctx->block_orig_page[b];
        int64_t op1 = ctx->block_orig_page_end[b];
        std::vector<int32_t> wblks;
        if (op0 >= 0 && op0 == op1) {
            auto it_p = elig_page_to_blk.find(op0 - 1);
            if (it_p != elig_page_to_blk.end()) wblks.push_back(it_p->second);
            wblks.push_back(b);
            auto it_n = elig_page_to_blk.find(op0 + 1);
            if (it_n != elig_page_to_blk.end()) wblks.push_back(it_n->second);
        } else {
            wblks.push_back(b);
        }
        std::string joined;
        for (int32_t wb : wblks) {
            const char * p = ctx->blk_text_ptr(wb);
            if (p && p[0] != '\0') {
                if (!joined.empty()) joined.push_back(' ');
                joined += p;
            }
        }
        return joined;
    };

    // Channel A: Bounded Dictionary BM25 + Content Stems (Multi-Term Set-Union Co-Occurrence) + Token fallback
    std::unordered_map<int32_t, float> lex_raw;
    std::unordered_map<int32_t, std::unordered_map<uint64_t, float>> blk_term_scores;
    std::unordered_set<int32_t> rare_hits;
    std::vector<BoundedDict::Posting> posts;
    std::unordered_set<std::string> q_id_norms;
    std::unordered_map<uint64_t, float> q_ep_stems;

    for (const auto & e : q_all) {
        if (e.spec >= 0.65f) q_id_norms.insert(e.norm);
        uint64_t kh = hash_str_key(e.norm, 2);
        uint32_t df = ctx->dict.query_postings(kh, ctx->block_gen.data(), ctx->block_state.data(), posts);
        if (!posts.empty() && !(df > 0.35f * N_pages && N_pages >= 16.0f)) {
            float idf = std::log(1.0f + (N_pages + 1.0f) / (static_cast<float>(df) + 0.5f));
            if (e.spec >= 0.65f) q_ep_stems[kh] = e.spec * idf;
            float w = (idf * idf) * e.spec / std::pow(static_cast<float>(std::max(1U, df)), 0.65f);
            for (const auto & p : posts) {
                float sc = w * (1.0f + 0.25f * std::log(static_cast<float>(std::max<uint8_t>(1, p.tf))));
                float & cur = blk_term_scores[p.blk][kh];
                if (sc > cur) cur = sc;
                if (idf >= 4.0f && e.spec >= 1.0f) rare_hits.insert(p.blk);
            }
        }
    }
    auto q_cstems = extract_content_stems(q_txt, q_id_norms);
    struct StemRec { bool has_p; float idf; uint64_t h; uint32_t df; std::vector<BoundedDict::Posting> ps; };
    std::vector<StemRec> s_recs;
    for (size_t ci = 0; ci < std::min<size_t>(48, q_cstems.size()); ++ci) {
        uint64_t csh = hash_str_key(q_cstems[ci], 3);
        std::vector<BoundedDict::Posting> cur_p;
        uint32_t df = ctx->dict.query_postings(csh, ctx->block_gen.data(), ctx->block_state.data(), cur_p);
        if (df > 0.35f * N_pages && N_pages >= 16.0f) continue;
        float idf = std::log(1.0f + (N_pages + 1.0f) / (static_cast<float>(df) + 0.5f));
        s_recs.push_back({!cur_p.empty(), idf, csh, df, std::move(cur_p)});
    }
    std::sort(s_recs.begin(), s_recs.end(), [](const StemRec & a, const StemRec & b) {
        if (a.has_p != b.has_p) return a.has_p > b.has_p;
        return a.idf > b.idf;
    });
    for (size_t ci = 0; ci < std::min<size_t>(24, s_recs.size()); ++ci) {
        const auto & sr = s_recs[ci];
        q_ep_stems[sr.h] = 0.80f * sr.idf;
        if (!sr.has_p) continue;
        float w = (sr.idf * sr.idf) * 0.55f / std::pow(static_cast<float>(std::max(1U, sr.df)), 0.65f);
        for (const auto & p : sr.ps) {
            float sc = w * (1.0f + 0.20f * std::log(static_cast<float>(std::max<uint8_t>(1, p.tf))));
            float & cur = blk_term_scores[p.blk][sr.h];
            if (sc > cur) cur = sc;
        }
    }
    for (const auto & kv : blk_term_scores) {
        int32_t pb = kv.first;
        const auto & tm = kv.second;
        float sum1 = 0.0f;
        for (const auto & tk : tm) sum1 += tk.second;
        int32_t dh1 = static_cast<int32_t>(tm.size());
        float sc1 = sum1 * (1.0f + 0.25f * static_cast<float>(std::min(4, std::max(0, dh1 - 1))));
        if (sc1 > lex_raw[pb]) lex_raw[pb] = sc1;
        int64_t op0 = ctx->block_orig_page[pb];
        int64_t op1 = ctx->block_orig_page_end[pb];
        if (op0 >= 0 && op0 == op1) {
            auto it_nb = elig_page_to_blk.find(op0 + 1);
            if (it_nb != elig_page_to_blk.end() && it_nb->second != pb && blk_term_scores.count(it_nb->second)) {
                int32_t nb = it_nb->second;
                auto ut = tm;
                for (const auto & tk : blk_term_scores[nb]) {
                    if (tk.second > ut[tk.first]) ut[tk.first] = tk.second;
                }
                float sumu = 0.0f;
                for (const auto & tk : ut) sumu += tk.second;
                int32_t dhu = static_cast<int32_t>(ut.size());
                float scu = sumu * (1.0f + 0.25f * static_cast<float>(std::min(4, std::max(0, dhu - 1))));
                if (scu > lex_raw[pb]) lex_raw[pb] = scu;
                if (scu > lex_raw[nb]) lex_raw[nb] = scu;
            }
        }
    }
    if (query_tokens && n_query_tokens > 0) {
        std::unordered_set<int32_t> uniq_q(query_tokens, query_tokens + n_query_tokens);
        for (int32_t tid : uniq_q) {
            uint32_t df = ctx->dict.query_postings(hash_tok_key(tid), ctx->block_gen.data(), ctx->block_state.data(), posts);
            if (!posts.empty() && !(df > 0.30f * N_pages && N_pages >= 16.0f)) {
                float idf = std::log(1.0f + (N_pages + 1.0f) / (static_cast<float>(df) + 0.5f));
                float w = (idf * idf) * 0.45f / std::pow(static_cast<float>(std::max(1U, df)), 0.70f);
                for (const auto & p : posts) {
                    lex_raw[p.blk] += w;
                    if (idf >= 5.0f && q_ids.empty()) rare_hits.insert(p.blk);
                }
            }
        }
    }

    std::vector<std::pair<int32_t, float>> lex_ranked(lex_raw.begin(), lex_raw.end());
    std::sort(lex_ranked.begin(), lex_ranked.end(), [&](const auto & a, const auto & b) {
        if (std::fabs(a.second - b.second) > 1e-6f) return a.second > b.second;
        return ctx->block_span1[a.first] > ctx->block_span1[b.first];
    });
    std::unordered_map<int32_t, int32_t> lex_rank;
    for (size_t i = 0; i < std::min<size_t>(32, lex_ranked.size()); ++i) lex_rank[lex_ranked[i].first] = static_cast<int32_t>(i + 1);

    // Channel B: Dense Causal-Centered Semantic Ctx + Per-Turn Continuity EMA + Gram-Schmidt Residual
    std::fill(ctx->tmp_sem_sims.begin(), ctx->tmp_sem_sims.end(), 0.0f);
    std::fill(ctx->tmp_sem_z.begin(), ctx->tmp_sem_z.end(), 0.0f);
    std::unordered_map<int32_t, int32_t> sem_rank;
    std::unordered_set<int32_t> gs_bridges;
    std::unordered_set<int32_t> turn_cont_blks;
    bool used_cont = false;
    bool has_q_cen = false;

    if (ctx->turn_topic_active && ctx->prev_turn_n > 0 && is_followup) {
        for (int32_t ti = 0; ti < ctx->prev_turn_n; ++ti) {
            int32_t pb = ctx->prev_turn_blocks[ti];
            if (pb >= 0 && pb < ctx->n_tot && ctx->block_valid[pb] &&
                ctx->block_gen[pb] == ctx->prev_turn_gens[ti] &&
                ctx->block_state[pb] != LLAMA_NOESIS_STATE_REVOKED &&
                (hist_q || ctx->block_state[pb] != LLAMA_NOESIS_STATE_SUPERSEDED)) {
                turn_cont_blks.insert(pb);
            }
        }
    }

    if (query_hidden && ctx->sem_seen_total > 0) {
        float nrm = 1e-12f;
        for (int32_t d = 0; d < ctx->D; ++d) {
            float v = query_hidden[d] - static_cast<float>(ctx->sem_mean[d]);
            ctx->tmp_q_raw[d] = v;
            ctx->tmp_q_cen[d] = v;
            nrm += v * v;
        }
        float inv = 1.0f / std::sqrt(nrm);
        for (int32_t d = 0; d < ctx->D; ++d) ctx->tmp_q_cen[d] *= inv;
        has_q_cen = true;

        if (is_followup && ctx->turn_topic_active) {
            float cos_p = 0.0f;
            for (int32_t d = 0; d < ctx->D; ++d) cos_p += ctx->tmp_q_cen[d] * ctx->turn_topic_ema[d];
            if (cos_p >= 0.15f) {
                float bn = 1e-12f;
                for (int32_t d = 0; d < ctx->D; ++d) {
                    float v = 0.82f * ctx->tmp_q_cen[d] + 0.18f * ctx->turn_topic_ema[d];
                    ctx->tmp_q_cen[d] = v;
                    bn += v * v;
                }
                float binv = 1.0f / std::sqrt(bn);
                for (int32_t d = 0; d < ctx->D; ++d) ctx->tmp_q_cen[d] *= binv;
                used_cont = true;
            }
        }

        std::vector<float> sims(elig.size(), 0.0f);
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (elig.size() >= 128)
        #endif
        for (int32_t i = 0; i < static_cast<int32_t>(elig.size()); ++i) {
            int32_t b = elig[i];
            const float * sb = ctx->sem_ctx.data() + static_cast<size_t>(b) * ctx->D;
            float acc = 0.0f;
            for (int32_t d = 0; d < ctx->D; ++d) acc += sb[d] * ctx->tmp_q_cen[d];
            sims[i] = acc;
            ctx->tmp_sem_sims[b] = acc;
        }
        std::vector<float> sz(elig.size(), 0.0f);
        robust_z_scores(sims.data(), static_cast<int32_t>(elig.size()), sz.data());
        for (size_t i = 0; i < elig.size(); ++i) ctx->tmp_sem_z[elig[i]] = sz[i];

        std::vector<int32_t> ord(elig.size());
        std::iota(ord.begin(), ord.end(), 0);
        size_t k_sem = std::min<size_t>(32, ord.size());
        std::partial_sort(ord.begin(), ord.begin() + k_sem, ord.end(), [&](int32_t a, int32_t b) { return sims[a] > sims[b]; });
        for (size_t r = 0; r < k_sem; ++r) sem_rank[elig[ord[r]]] = static_cast<int32_t>(r + 1);

        // Gram-Schmidt Orthogonal Residual Expansion (top-2 -> up to 10 bridges)
        if (k_sem >= 2) {
            const float * a1 = ctx->sem_ctx.data() + static_cast<size_t>(elig[ord[0]]) * ctx->D;
            const float * a2 = ctx->sem_ctx.data() + static_cast<size_t>(elig[ord[1]]) * ctx->D;
            std::vector<float> u1(ctx->D), u2(ctx->D), qp(ctx->D);
            float n1 = 1e-12f;
            for (int32_t d = 0; d < ctx->D; ++d) n1 += a1[d] * a1[d];
            float inv1 = 1.0f / std::sqrt(n1);
            for (int32_t d = 0; d < ctx->D; ++d) u1[d] = a1[d] * inv1;
            float dot21 = 0.0f, dotq1 = 0.0f;
            for (int32_t d = 0; d < ctx->D; ++d) { dot21 += a2[d] * u1[d]; dotq1 += ctx->tmp_q_cen[d] * u1[d]; }
            float n2 = 0.0f;
            for (int32_t d = 0; d < ctx->D; ++d) { u2[d] = a2[d] - dot21 * u1[d]; n2 += u2[d] * u2[d]; }
            for (int32_t d = 0; d < ctx->D; ++d) qp[d] = ctx->tmp_q_cen[d] - dotq1 * u1[d];
            if (n2 > 1e-10f) {
                float inv2 = 1.0f / std::sqrt(n2);
                float dotq2 = 0.0f;
                for (int32_t d = 0; d < ctx->D; ++d) { u2[d] *= inv2; dotq2 += qp[d] * u2[d]; }
                for (int32_t d = 0; d < ctx->D; ++d) qp[d] -= dotq2 * u2[d];
            }
            float nqp = 0.0f;
            for (int32_t d = 0; d < ctx->D; ++d) nqp += qp[d] * qp[d];
            if (nqp > 1e-10f) {
                float invp = 1.0f / std::sqrt(nqp);
                for (int32_t d = 0; d < ctx->D; ++d) qp[d] *= invp;
                std::vector<std::pair<float, int32_t>> p_sc(elig.size());
                for (size_t i = 0; i < elig.size(); ++i) {
                    int32_t b = elig[i];
                    const float * sb = ctx->sem_ctx.data() + static_cast<size_t>(b) * ctx->D;
                    float acc = 0.0f;
                    for (int32_t d = 0; d < ctx->D; ++d) acc += sb[d] * qp[d];
                    if (0.85f * acc > ctx->tmp_sem_sims[b]) ctx->tmp_sem_sims[b] = 0.85f * acc;
                    p_sc[i] = {acc, b};
                }
                size_t k_p = std::min<size_t>(26, p_sc.size());
                std::partial_sort(p_sc.begin(), p_sc.begin() + k_p, p_sc.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
                for (size_t i = 0; i < k_p && gs_bridges.size() < 10; ++i) {
                    int32_t b = p_sc[i].second;
                    auto it = sem_rank.find(b);
                    if ((it == sem_rank.end() || it->second > 16) && p_sc[i].first > 0.15f) gs_bridges.insert(b);
                }
            }
        }
    }

    // Channel C: Quest Attention Upper Bound (last global layer, fixed O(N_tot * Dh))
    std::fill(ctx->tmp_quest_z.begin(), ctx->tmp_quest_z.end(), 0.0f);
    std::unordered_map<int32_t, int32_t> quest_rank;
    if (query_q) {
        int32_t li = ctx->L_g - 1;
        float inv_sqd = 1.0f / std::sqrt(static_cast<float>(ctx->Dh));
        std::vector<float> qsc(elig.size(), -1e30f);
        for (size_t i = 0; i < elig.size(); ++i) {
            int32_t b = elig[i];
            float best_h = -1e30f;
            for (int32_t h = 0; h < ctx->Hkv; ++h) {
                const float * qh = query_q + static_cast<size_t>(h) * ctx->Dh;
                const float * mn = ctx->p_kmin.data() + ctx->ks_blk_off(li, h, b);
                const float * mx = ctx->p_kmax.data() + ctx->ks_blk_off(li, h, b);
                float acc = 0.0f;
                for (int32_t d = 0; d < ctx->Dh; ++d) {
                    acc += (qh[d] >= 0.0f) ? (qh[d] * mx[d]) : (qh[d] * mn[d]);
                }
                acc *= inv_sqd;
                if (ctx->cfg.enable_log_mult_bias) acc += ctx->block_log_m_max[b];
                if (acc > best_h) best_h = acc;
            }
            qsc[i] = best_h;
        }
        std::vector<float> qz(elig.size(), 0.0f);
        robust_z_scores(qsc.data(), static_cast<int32_t>(elig.size()), qz.data());
        for (size_t i = 0; i < elig.size(); ++i) ctx->tmp_quest_z[elig[i]] = qz[i];
        std::vector<int32_t> ord(elig.size());
        std::iota(ord.begin(), ord.end(), 0);
        size_t kq = std::min<size_t>(32, ord.size());
        std::partial_sort(ord.begin(), ord.begin() + kq, ord.end(), [&](int32_t a, int32_t b) { return qsc[a] > qsc[b]; });
        for (size_t r = 0; r < kq; ++r) quest_rank[elig[ord[r]]] = static_cast<int32_t>(r + 1);
    }

    // Channel D: Compact Episode / Topic-Direction Gist Scoring (O(n_ep), 0 B dynamic growth!)
    std::fill(ctx->tmp_ep_blk_sc.begin(), ctx->tmp_ep_blk_sc.end(), 0.0f);
    std::fill(ctx->tmp_ep_blk_id.begin(), ctx->tmp_ep_blk_id.end(), -1);
    std::unordered_map<int32_t, int32_t> ep_rank;
    if (ctx->cfg.enable_episode_gist && ctx->ep_cnt > 0) {
        std::vector<int32_t> veps;
        for (int32_t e = 0; e < ctx->n_ep; ++e) if (ctx->ep_valid[e]) veps.push_back(e);
        if (!veps.empty()) {
            std::vector<float> ep_d(veps.size(), 0.0f), ep_l(veps.size(), 0.0f), ep_dz(veps.size(), 0.0f);
            float q_tot_w = 1e-6f;
            for (const auto & kv : q_ep_stems) q_tot_w += kv.second;
            if (has_q_cen) {
                ctx->project_gist_vec(ctx->tmp_q_raw.data(), ctx->tmp_q_gist.data());
            }
            for (size_t i = 0; i < veps.size(); ++i) {
                int32_t e = veps[i];
                if (has_q_cen) {
                    const float * gp = ctx->ep_gist.data() + static_cast<size_t>(e) * ctx->ep_d;
                    const float * tp = ctx->ep_tail.data() + static_cast<size_t>(e) * ctx->ep_d;
                    const float * dp = ctx->ep_dir.data()  + static_cast<size_t>(e) * ctx->ep_d;
                    const float * qg = ctx->tmp_q_gist.data();
                    float sg = 0.0f, st = 0.0f, sgd = 0.0f, ngd = 1e-12f;
                    for (int32_t d = 0; d < ctx->ep_d; ++d) {
                        sg += gp[d] * qg[d];
                        st += tp[d] * qg[d];
                        float gd = gp[d] + 0.30f * dp[d];
                        sgd += gd * qg[d];
                        ngd += gd * gd;
                    }
                    sgd /= std::sqrt(ngd);
                    ep_d[i] = std::max(sg, std::max(0.92f * sgd, 0.88f * st));
                }
                if (!q_ep_stems.empty()) {
                    const uint64_t * rh = ctx->ep_stem_h.data() + static_cast<size_t>(e) * llama_noesis_halo_ctx::kEpStems;
                    const float    * rw = ctx->ep_stem_w.data() + static_cast<size_t>(e) * llama_noesis_halo_ctx::kEpStems;
                    float hw = 0.0f; int32_t hc = 0;
                    for (int32_t k = 0; k < llama_noesis_halo_ctx::kEpStems; ++k) {
                        auto it = q_ep_stems.find(rh[k]);
                        if (rh[k] != 0ULL && it != q_ep_stems.end()) {
                            hw += it->second * (1.0f + 0.20f * std::min(3.0f, rw[k]));
                            hc++;
                        }
                    }
                    if (hc > 0) ep_l[i] = (hw / q_tot_w) * (1.0f + 0.35f * static_cast<float>(hc - 1));
                }
            }
            robust_z_scores(ep_d.data(), static_cast<int32_t>(veps.size()), ep_dz.data());
            std::vector<std::pair<float, int32_t>> ep_sc;
            for (size_t i = 0; i < veps.size(); ++i) {
                float sd = std::max(0.0f, std::min(1.0f, 0.50f * ((ep_d[i] - 0.10f) / 0.40f) + 0.50f * ((ep_dz[i] - 1.5f) / 3.5f)));
                float sl = (ep_l[i] > 0.0f) ? (ep_l[i] / (ep_l[i] + 0.85f)) : 0.0f;
                float tot = std::min(1.0f, std::max(sd, sl) + 0.25f * std::min(sd, sl));
                if (tot > 0.05f) ep_sc.emplace_back(tot, veps[i]);
            }
            std::sort(ep_sc.begin(), ep_sc.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            for (size_t ei = 0; ei < std::min<size_t>(12, ep_sc.size()); ++ei) {
                int32_t e = ep_sc[ei].second;
                float se = ep_sc[ei].first;
                for (int32_t b : elig) {
                    if (ctx->block_orig_page_end[b] >= ctx->ep_p0[e] && ctx->block_orig_page[b] <= ctx->ep_p1[e]) {
                        if (se > ctx->tmp_ep_blk_sc[b]) {
                            ctx->tmp_ep_blk_sc[b] = se;
                            ctx->tmp_ep_blk_id[b] = e;
                        }
                    }
                }
            }
            std::vector<std::pair<float, int32_t>> ep_blks;
            for (int32_t b : elig) if (ctx->tmp_ep_blk_sc[b] > 0.10f) ep_blks.emplace_back(ctx->tmp_ep_blk_sc[b], b);
            std::sort(ep_blks.begin(), ep_blks.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            for (size_t r = 0; r < std::min<size_t>(32, ep_blks.size()); ++r) ep_rank[ep_blks[r].second] = static_cast<int32_t>(r + 1);
        }
    }

    // Step 2a: Asymmetric RRF Pool (<= 40)
    std::unordered_set<int32_t> cand_union;
    for (const auto & kv : lex_rank) cand_union.insert(kv.first);
    for (const auto & kv : sem_rank) cand_union.insert(kv.first);
    for (const auto & kv : ep_rank)  cand_union.insert(kv.first);
    for (const auto & kv : quest_rank) cand_union.insert(kv.first);
    for (int32_t b : turn_cont_blks) cand_union.insert(b);

    std::vector<std::pair<int32_t, float>> rrf_vec;
    for (int32_t b : cand_union) {
        int32_t rs = sem_rank.count(b) ? sem_rank[b] : 1000;
        int32_t rl = lex_rank.count(b) ? lex_rank[b] : 1000;
        int32_t re = ep_rank.count(b)  ? ep_rank[b]  : 1000;
        int32_t rq = quest_rank.count(b) ? quest_rank[b] : 1000;
        float sc = (1.4f / (60.0f + rs)) + (1.1f / (60.0f + rl)) + (1.3f / (60.0f + re)) + (0.8f / (60.0f + rq));
        if (used_cont && turn_cont_blks.count(b)) sc += 0.008f;
        rrf_vec.emplace_back(b, sc);
    }
    std::sort(rrf_vec.begin(), rrf_vec.end(), [](const auto & a, const auto & b) { return a.second > b.second; });

    std::vector<int32_t> pool;
    std::unordered_set<int32_t> in_pool;
    for (size_t i = 0; i < std::min<size_t>(26, rrf_vec.size()); ++i) {
        pool.push_back(rrf_vec[i].first);
        in_pool.insert(rrf_vec[i].first);
    }
    for (size_t i = 0; i < std::min<size_t>(8, lex_ranked.size()); ++i) {
        if (in_pool.insert(lex_ranked[i].first).second) pool.push_back(lex_ranked[i].first);
    }
    for (int32_t b : gs_bridges) {
        if (pool.size() < 36 && in_pool.insert(b).second) pool.push_back(b);
    }

    // Deduplicate Tier-D vs Tier-R/M/L/XL (prefer finer verbatim Tier-D!)
    std::unordered_set<int64_t> covered_pages;
    auto tier_rank = [](uint8_t t) -> int {
        if (t == LLAMA_NOESIS_TIER_D)  return 0;
        if (t == LLAMA_NOESIS_TIER_R)  return 1;
        if (t == LLAMA_NOESIS_TIER_M)  return 2;
        if (t == LLAMA_NOESIS_TIER_L)  return 3;
        return 4;
    };
    std::sort(pool.begin(), pool.end(), [&](int32_t a, int32_t b) {
        int ta = tier_rank(ctx->block_tier[a]), tb = tier_rank(ctx->block_tier[b]);
        if (ta != tb) return ta < tb;
        return ctx->block_span1[a] > ctx->block_span1[b];
    });

    std::vector<int32_t> dedup_pool;
    for (int32_t b : pool) {
        int64_t op0 = ctx->block_orig_page[b], op1 = ctx->block_orig_page_end[b];
        if (op0 == op1) {
            if (op0 >= 0 && covered_pages.count(op0)) continue;
            if (op0 >= 0) covered_pages.insert(op0);
        } else {
            bool ov = false;
            for (int64_t p : covered_pages) if (op0 <= p && p <= op1) { ov = true; break; }
            if (ov) continue;
        }
        dedup_pool.push_back(b);
    }

    // Step 2b & 3: Calibrated S_raw + Honest Soft-ID + 2-bit Belief
    std::unordered_map<int32_t, float> raw_sc, adj_sc, mid_map;
    std::unordered_map<int32_t, std::string> win_txt_cache;
    bool has_exact_code_match = false;
    for (int32_t b : dedup_pool) {
        if (ctx->block_state[b] == LLAMA_NOESIS_STATE_REVOKED) continue;
        float lv = lex_raw.count(b) ? lex_raw[b] : 0.0f;
        float s_lex = (lv > 0.0f) ? (lv / (lv + 12.0f)) : 0.0f;
        float s_sem = std::min(1.0f, 0.5f * std::max(0.0f, (ctx->tmp_sem_sims[b] - 0.08f) / 0.38f) +
                                     0.5f * std::max(0.0f, (ctx->tmp_sem_z[b] - 1.5f) / 3.5f));
        float s_q   = std::max(0.0f, std::min(1.0f, (ctx->tmp_quest_z[b] - 1.5f) / 4.5f));
        float s_page = std::max(s_lex, s_sem) + 0.22f * std::min(s_lex, s_sem) + 0.10f * s_q;
        float u_sc   = s_page + 0.30f * ctx->tmp_ep_blk_sc[b] * (0.45f + 0.55f * s_page);
        if (used_cont && turn_cont_blks.count(b)) u_sc += 0.06f;
        float sr = (u_sc <= 0.85f) ? u_sc : (0.85f + 0.15f * (1.0f - std::exp(-(u_sc - 0.85f) / 0.35f)));
        raw_sc[b] = sr;

        float m_id = 1.0f;
        if (!q_ids.empty()) {
            std::string wt = decode_window_text(b);
            win_txt_cache[b] = wt;
            if (!wt.empty()) {
                m_id = identifier_match_ratio(q_ids, wt);
            }
        }
        mid_map[b] = m_id;
        if (has_code_id && m_id >= 0.99f) has_exact_code_match = true;
    }

    float alpha_eff = has_exact_code_match ? 0.45f : (has_code_id ? ctx->cfg.alpha_soft_id : 0.10f);
    std::vector<std::pair<int32_t, float>> ranked;
    float max_raw = 0.0f;
    for (const auto & kv : raw_sc) {
        int32_t b = kv.first;
        float sr = kv.second;
        if (sr > max_raw) max_raw = sr;
        float pen_id  = alpha_eff * (1.0f - mid_map[b]);
        float pen_sup = (ctx->block_state[b] == LLAMA_NOESIS_STATE_SUPERSEDED) ? eff_beta_sup : 0.0f;
        float prio_adj = 0.0f;
        if (ctx->cfg.enable_priority_decay) {
            uint8_t bp = ctx->block_prio[b];
            if (bp == LLAMA_NOESIS_PRIO_P0_USER) prio_adj = 0.04f;
            else if (bp == LLAMA_NOESIS_PRIO_P1_TERM) prio_adj = 0.02f;
            else if (bp == LLAMA_NOESIS_PRIO_P3_CASUAL) prio_adj = -0.08f;
        }
        float a = sr + prio_adj - pen_id - pen_sup;
        adj_sc[b] = a;
        ranked.emplace_back(b, a);
    }

    auto finish_abstain = [&](const char * why) {
        out_res->regime = LLAMA_NOESIS_REGIME_ABSTAINED;
        out_res->abstained = true;
        out_res->k_slots_cap = 0;
        out_res->forced_max_frac = 1.0f;
        out_res->max_raw = max_raw;
        std::snprintf(out_res->reason, sizeof(out_res->reason), "%s", why);
        if (commit_turn_state) ctx->turn_idx++;
        ctx->last_abstained = true;
        ctx->last_regime = LLAMA_NOESIS_REGIME_ABSTAINED;
        ctx->last_used_continuity = false;
        ctx->last_route_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    };

    if (ranked.empty()) { finish_abstain("no_candidates"); return; }
    std::sort(ranked.begin(), ranked.end(), [&](const auto & a, const auto & b) {
        if (std::fabs(a.second - b.second) > 1e-6f) return a.second > b.second;
        float la = lex_raw.count(a.first) ? lex_raw[a.first] : 0.0f;
        float lb = lex_raw.count(b.first) ? lex_raw[b.first] : 0.0f;
        if (std::fabs(la - lb) > 1e-6f) return la > lb;
        if (std::fabs(ctx->tmp_sem_sims[a.first] - ctx->tmp_sem_sims[b.first]) > 1e-6f)
            return ctx->tmp_sem_sims[a.first] > ctx->tmp_sem_sims[b.first];
        return ctx->block_span1[a.first] > ctx->block_span1[b.first];
    });
    int32_t top_b = ranked[0].first;
    float top_adj = ranked[0].second;
    out_res->max_raw = max_raw;
    out_res->top_adj = top_adj;
    float max_ep_score = 0.0f;
    for (int32_t b : elig) if (ctx->tmp_ep_blk_sc[b] > max_ep_score) max_ep_score = ctx->tmp_ep_blk_sc[b];

    // Step 4: Always-ON Calibrated Dual Abstention Gate
    const bool followup_recency_rescue = has_explicit_followup && !has_code_id && ctx->r_cnt > 0;
    if (max_raw < ctx->cfg.tau_rel && rare_hits.empty() && !used_cont && !followup_recency_rescue &&
        !(!has_code_id && max_ep_score >= 0.45f && max_raw >= 0.13f)) {
        finish_abstain("relevance_floor");
        return;
    }
    if (!q_ids.empty() || !q_titled.empty()) {
        std::string wt_top = win_txt_cache.count(top_b) ? win_txt_cache[top_b] : decode_window_text(top_b);
        float top_m_id = mid_map.count(top_b) ? mid_map[top_b] : 1.0f;
        bool has_absent_code = false;
        {
            // Scope absent-code check to the final question/paragraph (<=384 bytes, preferring
            // text after the last "\n\n" when >=24 bytes) so live-window filler before the
            // actual question never poisons abstention. Abstain only if NO code/proper entity
            // in that tail matches top_b or the archive dictionary.
            std::string q_tail = (q_txt.size() > 384) ? q_txt.substr(q_txt.size() - 384) : q_txt;
            size_t para_pos = q_tail.rfind("\n\n");
            if (para_pos != std::string::npos && q_tail.size() - (para_pos + 2) >= 24) {
                q_tail = q_tail.substr(para_pos + 2);
            }
            auto tail_ids = extract_identifiers(q_tail, true);
            int32_t code_q_total = 0;
            int32_t code_q_hard  = 0;
            int32_t code_q_present = 0;
            for (const auto & qi : tail_ids) {
                if (qi.spec >= 1.25f && qi.norm.size() >= 4) {
                    code_q_total++;
                    if (qi.spec >= 1.40f) code_q_hard++;
                    if (identifier_match_ratio({qi}, wt_top) > 0.0f) {
                        code_q_present++;
                        continue;
                    }
                    ctx->dict.query_postings(hash_str_key(qi.norm, 2), ctx->block_gen.data(), ctx->block_state.data(), posts);
                    if (!posts.empty()) {
                        code_q_present++;
                    }
                }
            }
            // In explicit follow-up / coding edit instructions ("add RateLimiter to the previous code"),
            // introducing a new CamelCase symbol (spec < 1.40) must NOT wipe recall to 0.
            if (code_q_total > 0 && code_q_present == 0 && top_m_id == 0.0f &&
                (!has_explicit_followup || code_q_hard > 0)) {
                has_absent_code = true;
            }
        }
        bool has_titled_conflict = false;
        auto wt_titled = extract_titled_pairs(wt_top);
        for (const auto & qp : q_titled) {
            ctx->dict.query_postings(hash_str_key(qp.second, 2), ctx->block_gen.data(), ctx->block_state.data(), posts);
            if (posts.empty()) {
                for (const auto & wp : wt_titled) {
                    if (wp.first == qp.first && wp.second != qp.second) { has_titled_conflict = true; break; }
                }
            }
            if (has_titled_conflict) break;
        }
        // v2.4 Check (iii): Natural-language proper-noun subject(s) absent from archive (ns=2 & ns=3)
        std::vector<IdentEntry> nl_proper_q;
        std::unordered_set<std::string> q_norm_set;
        for (const auto & qi : q_ids) {
            q_norm_set.insert(qi.norm);
            bool all_alpha = !qi.norm.empty();
            for (unsigned char ch : qi.norm) if (!std::isalpha(ch)) { all_alpha = false; break; }
            if (qi.spec >= 0.95f && qi.norm.size() >= 4 && all_alpha) nl_proper_q.push_back(qi);
        }
        std::vector<IdentEntry> absent_nl_proper;
        if (!used_cont && !has_explicit_followup && !nl_proper_q.empty() && top_m_id == 0.0f) {
            for (const auto & qi : nl_proper_q) {
                ctx->dict.query_postings(hash_str_key(qi.norm, 2), ctx->block_gen.data(), ctx->block_state.data(), posts);
                if (!posts.empty()) continue;
                std::string stm = light_stem(qi.norm);
                if (stm.size() >= 3) {
                    ctx->dict.query_postings(hash_str_key(stm, 3), ctx->block_gen.data(), ctx->block_state.data(), posts);
                    if (!posts.empty()) continue;
                }
                absent_nl_proper.push_back(qi);
            }
        }
        bool all_nl_absent = !nl_proper_q.empty() && (absent_nl_proper.size() == nl_proper_q.size());
        bool has_absent_nl_multi = all_nl_absent && (absent_nl_proper.size() >= 2);
        bool has_absent_nl_single = all_nl_absent && (absent_nl_proper.size() == 1);

        if (has_absent_code) { finish_abstain("absent_code_entity"); return; }
        if (has_titled_conflict) { finish_abstain("titled_entity_conflict"); return; }
        if (has_absent_nl_multi) { finish_abstain("absent_nl_entities"); return; }
        if (has_absent_nl_single && max_raw < 0.72f) {
            float best_alt_sc = -1.0f;
            std::unordered_set<std::string> seen_alt;
            for (size_t ri = 0; ri < std::min<size_t>(3, ranked.size()); ++ri) {
                int32_t cb = ranked[ri].first;
                std::string wt_c = win_txt_cache.count(cb) ? win_txt_cache[cb] : decode_window_text(cb);
                auto c_ids = extract_identifiers(wt_c, true);
                for (const auto & ci : c_ids) {
                    if (ci.spec < 0.95f || q_norm_set.count(ci.norm) || !seen_alt.insert(ci.norm).second) continue;
                    if (identifier_match_ratio({ci}, wt_top) > top_m_id) {
                        uint32_t df_a = ctx->dict.query_postings(hash_str_key(ci.norm, 2), ctx->block_gen.data(), ctx->block_state.data(), posts);
                        float idf_a = std::log(1.0f + (N_pages + 1.0f) / (static_cast<float>(std::max(1U, df_a)) + 0.5f));
                        float l_alt = !posts.empty() ? ((idf_a * idf_a) * ci.spec / std::pow(static_cast<float>(std::max(1U, df_a)), 0.65f)) : 8.0f;
                        float s_lex_a = l_alt / (l_alt + 12.0f);
                        float s_sem_t = std::max(0.0f, std::min(1.0f, 0.5f * ((ctx->tmp_sem_sims[top_b] - 0.08f) / 0.42f) + 0.5f * ((ctx->tmp_sem_z[top_b] - 2.0f) / 4.0f)));
                        float s_alt = std::min(1.0f, std::max(s_lex_a, s_sem_t) + 0.20f * std::min(s_lex_a, s_sem_t));
                        if (s_alt > best_alt_sc) best_alt_sc = s_alt;
                    }
                    if (seen_alt.size() >= 8) break;
                }
            }
            float lam_swap = top_adj - best_alt_sc;
            if (best_alt_sc > ctx->cfg.tau_alt && lam_swap < ctx->cfg.tau_swap) {
                finish_abstain("nl_counterfactual_swap");
                return;
            }
        }
    }

    // Step 5: Adaptive Peaked vs Flat-Hybrid + MMR + Balanced +/-1 Neighbor & Top-2 Episode Header Expansion
    float s5 = ranked[std::min<size_t>(4, ranked.size() - 1)].second;
    float delta5 = top_adj - s5;
    // Carbon MAJOR-5: Multi-entity query where top_b misses >=1 entity MUST enter flat_hybrid!
    bool multi_ent_incomplete = (q_ids.size() >= 2 && mid_map[top_b] < 0.99f);
    bool is_peaked = (!multi_ent_incomplete) && (top_adj >= ctx->cfg.tau_peak_conf) &&
                     ((has_exact_code_match && delta5 >= ctx->cfg.tau_peak_delta5) ||
                      (!q_ids.empty() && delta5 >= 0.35f && top_adj >= 0.72f && mid_map[top_b] >= 0.99f));
    const int32_t max_recall_blks = std::min<int32_t>(64, std::max<int32_t>(1, ctx->cfg.recall_slots / std::max<int32_t>(1, ctx->P)));
    const bool weak_followup_mode = followup_recency_rescue && max_raw < ctx->cfg.tau_rel && !used_cont;
    int32_t k_blk_cap = std::min(max_recall_blks, is_peaked ? ctx->cfg.k_blk_peaked : (weak_followup_mode ? 8 : ctx->cfg.k_blk_flat));
    float eta_time = is_peaked ? 0.0f : ((t0 <= 8192) ? 0.12f : std::min(ctx->cfg.eta_time_flat, 0.28f));
    float min_keep = top_adj * (is_peaked ? 0.72f : 0.40f);
    bool top_active = (!hist_q) && (ctx->block_state[top_b] != LLAMA_NOESIS_STATE_SUPERSEDED);
    bool peaked_require_exact_id = is_peaked && (has_exact_code_match || (!q_ids.empty() && mid_map[top_b] >= 0.99f));

    std::vector<int32_t> remaining;
    for (size_t i = 0; i < std::min<size_t>(28, ranked.size()); ++i) remaining.push_back(ranked[i].first);

    std::vector<int32_t> selected;
    std::unordered_set<int32_t> sel_set;
    std::unordered_set<int64_t> sel_raw_pages;
    std::vector<std::pair<int64_t, int64_t>> sel_coarse_ranges;
    auto overlaps_selected = [&](int32_t cb) -> bool {
        int64_t c0 = ctx->block_orig_page[cb], c1 = ctx->block_orig_page_end[cb];
        if (c0 < 0) return false;
        if (c0 == c1) {
            if (sel_raw_pages.count(c0)) return true;
            for (const auto & rg : sel_coarse_ranges) if (rg.first <= c0 && c0 <= rg.second) return true;
            return false;
        }
        for (int64_t rp : sel_raw_pages) if (c0 <= rp && rp <= c1) return true;
        for (const auto & rg : sel_coarse_ranges) if (c0 <= rg.second && rg.first <= c1) return true;
        return false;
    };
    auto record_selected = [&](int32_t cb) {
        selected.push_back(cb);
        sel_set.insert(cb);
        int64_t c0 = ctx->block_orig_page[cb], c1 = ctx->block_orig_page_end[cb];
        if (c0 >= 0) {
            if (c0 == c1) sel_raw_pages.insert(c0);
            else sel_coarse_ranges.emplace_back(c0, c1);
        }
    };
    int32_t seed_count = 0;
    while (!remaining.empty() && static_cast<int32_t>(selected.size()) < k_blk_cap) {
        int32_t best_b = -1;
        float best_gain = -1e9f;
        for (int32_t b : remaining) {
            if (!selected.empty() && top_active && ctx->block_state[b] == LLAMA_NOESIS_STATE_SUPERSEDED) continue;
            if (overlaps_selected(b)) continue;
            float sc = adj_sc[b];
            if (!selected.empty() && sc < min_keep) {
                if (is_peaked || !gs_bridges.count(b) || sc < ctx->cfg.tau_rel) continue;
            }
            if (!selected.empty() && peaked_require_exact_id && mid_map[b] < 0.99f) continue;
            float sig = 1.0f / (1.0f + std::exp(-4.0f * sc));
            float gain = sig;
            if (!selected.empty()) {
                float max_sim = -1.0f;
                const float * cb = ctx->sem_iso.data() + static_cast<size_t>(b) * ctx->D;
                for (int32_t j : selected) {
                    const float * cj = ctx->sem_iso.data() + static_cast<size_t>(j) * ctx->D;
                    float dot = 0.0f;
                    for (int32_t d = 0; d < ctx->D; ++d) dot += cb[d] * cj[d];
                    if (dot > max_sim) max_sim = dot;
                }
                float t_pen = 0.0f;
                if (eta_time > 0.0f) {
                    int64_t pb = ctx->block_span0[b];
                    for (int32_t j : selected) {
                        if (std::llabs(pb - ctx->block_span0[j]) <= 512) { t_pen = eta_time; break; }
                    }
                }
                gain = sig - 0.35f * (max_sim + t_pen);
            }
            if (gain > best_gain) { best_gain = gain; best_b = b; }
        }
        if (best_b < 0) break;
        remaining.erase(std::remove(remaining.begin(), remaining.end(), best_b), remaining.end());
        if (!sel_set.count(best_b) && !overlaps_selected(best_b)) {
            record_selected(best_b);
            seed_count++;
            // Balanced +/-1 logical neighbor expansion (zero coarse/fine overlap + mid-clause op+1 code rescue)
            int64_t op0 = ctx->block_orig_page[best_b];
            int64_t op1 = ctx->block_orig_page_end[best_b];
            bool active_midclause = false;
            std::unordered_set<std::string> best_codes;
            if (op0 >= 0 && op0 == op1 &&
                ctx->block_state[best_b] != LLAMA_NOESIS_STATE_SUPERSEDED &&
                ctx->block_state[best_b] != LLAMA_NOESIS_STATE_REVOKED) {
                const char * btp = ctx->blk_text_ptr(best_b);
                if (btp && btp[0] != '\0') {
                    std::string bts(btp);
                    while (!bts.empty() && std::isspace(static_cast<unsigned char>(bts.back()))) bts.pop_back();
                    if (!bts.empty() && bts.back() != '.' && bts.back() != '!' && bts.back() != '?') {
                        active_midclause = true;
                        for (const auto & ci : extract_identifiers(bts, true)) {
                            if (ci.spec >= 1.40f) best_codes.insert(ci.norm);
                        }
                    }
                }
            }
            if (op0 >= 0 && op0 == op1) {
                const bool wide_nb = (!is_peaked && seed_count <= 2);
                const int64_t nb_pages[4] = {op1 + 1, op0 - 1, op1 + 2, op0 - 2};
                const int32_t nb_lim = wide_nb ? 4 : 2;
                for (int32_t nbi = 0; nbi < nb_lim; ++nbi) {
                    const int64_t np = nb_pages[nbi];
                    if (np < 0 || static_cast<int32_t>(selected.size()) >= k_blk_cap) continue;
                    auto it = elig_page_to_blk.find(np);
                    if (it != elig_page_to_blk.end()) {
                        int32_t nb = it->second;
                        if (sel_set.count(nb) || overlaps_selected(nb)) continue;
                        if (ctx->block_state[nb] == LLAMA_NOESIS_STATE_REVOKED) continue;
                        bool allow_nb = !(top_active && ctx->block_state[nb] == LLAMA_NOESIS_STATE_SUPERSEDED);
                        if (!allow_nb && active_midclause &&
                            ctx->block_orig_page[nb] == op1 + 1 && ctx->block_orig_page_end[nb] == op1 + 1) {
                            const char * ntp = ctx->blk_text_ptr(nb);
                            if (ntp && ntp[0] != '\0') {
                                for (const auto & ci : extract_identifiers(std::string(ntp), true)) {
                                    if (ci.spec >= 1.40f && !best_codes.count(ci.norm)) { allow_nb = true; break; }
                                }
                            }
                        }
                        if (allow_nb) {
                            record_selected(nb);
                            remaining.erase(std::remove(remaining.begin(), remaining.end(), nb), remaining.end());
                        }
                    }
                }
            }
            // Top-2 conversational episode header page attachment
            if (!is_peaked && ctx->cfg.enable_episode_gist && seed_count <= 2 &&
                static_cast<int32_t>(selected.size()) < k_blk_cap) {
                int32_t pep = ctx->tmp_ep_blk_id[best_b];
                if (pep >= 0 && pep < ctx->n_ep && ctx->ep_valid[pep]) {
                    auto it_h = elig_page_to_blk.find(ctx->ep_hdr_p[pep]);
                    if (it_h != elig_page_to_blk.end()) {
                        int32_t hb = it_h->second;
                        if (!sel_set.count(hb) && !overlaps_selected(hb) &&
                            ctx->block_state[hb] != LLAMA_NOESIS_STATE_REVOKED &&
                            !(top_active && ctx->block_state[hb] == LLAMA_NOESIS_STATE_SUPERSEDED)) {
                            record_selected(hb);
                            remaining.erase(std::remove(remaining.begin(), remaining.end(), hb), remaining.end());
                        }
                    }
                }
            }
        }
    }

    // Contiguous Immediate-Previous-Turn Tier-R Bridge:
    // In flat-hybrid / follow-up turns, use remaining unused recall slots to bridge the
    // most recently evicted Tier-R pages right behind the GPU live window so 1-turn-ago
    // details (code, constraints, Japanese multi-turn specs) stay verbatim and contiguous.
    if (!is_peaked && static_cast<int32_t>(selected.size()) < max_recall_blks) {
        const int32_t spare = max_recall_blks - static_cast<int32_t>(selected.size());
        int32_t recency_budget = 0;
        if (weak_followup_mode) {
            recency_budget = std::min<int32_t>(16, spare);
        } else if (has_explicit_followup) {
            recency_budget = std::min<int32_t>(12, spare);
        } else if (t0 <= 32768) {
            recency_budget = std::min<int32_t>(6, spare);
        }
        if (recency_budget > 0) {
            std::vector<int32_t> recent_r;
            recent_r.reserve(static_cast<size_t>(std::max(0, ctx->r_cnt)));
            for (int32_t b = ctx->r_off; b < ctx->r_off + ctx->n_r; ++b) {
                if (!ctx->block_valid[b]) continue;
                if (ctx->block_state[b] == LLAMA_NOESIS_STATE_REVOKED) continue;
                if (top_active && ctx->block_state[b] == LLAMA_NOESIS_STATE_SUPERSEDED) continue;
                if (ctx->cfg.enable_priority_decay && ctx->block_prio[b] == LLAMA_NOESIS_PRIO_P3_CASUAL) continue;
                recent_r.push_back(b);
            }
            std::sort(recent_r.begin(), recent_r.end(), [&](int32_t a, int32_t b) {
                return ctx->block_orig_page[a] > ctx->block_orig_page[b];
            });
            int32_t added_r = 0;
            for (int32_t rb : recent_r) {
                if (added_r >= recency_budget || static_cast<int32_t>(selected.size()) >= max_recall_blks) break;
                if (sel_set.count(rb) || overlaps_selected(rb)) continue;
                record_selected(rb);
                added_r++;
            }
        }
    }

    for (int32_t b : selected) {
        ctx->record_block_hit(b, ctx->sealed_pages_total);
    }

    // Update fixed O(1) per-turn continuity EMA
    if (commit_turn_state) {
        ctx->turn_idx++;
        if (has_q_cen) {
            if (!ctx->turn_topic_active) {
                ctx->turn_topic_ema = ctx->tmp_q_cen;
                ctx->turn_topic_active = true;
            } else {
                float c_t = 0.0f;
                for (int32_t d = 0; d < ctx->D; ++d) c_t += ctx->turn_topic_ema[d] * ctx->tmp_q_cen[d];
                if (c_t < 0.10f) {
                    ctx->turn_topic_ema = ctx->tmp_q_cen;
                } else {
                    float nrm = 1e-12f;
                    for (int32_t d = 0; d < ctx->D; ++d) {
                        ctx->turn_topic_ema[d] = 0.45f * ctx->turn_topic_ema[d] + 0.55f * ctx->tmp_q_cen[d];
                        nrm += ctx->turn_topic_ema[d] * ctx->turn_topic_ema[d];
                    }
                    float inv = 1.0f / std::sqrt(nrm);
                    for (int32_t d = 0; d < ctx->D; ++d) ctx->turn_topic_ema[d] *= inv;
                }
            }
        }
        ctx->prev_turn_n = std::min<int32_t>(8, static_cast<int32_t>(selected.size()));
        for (int32_t i = 0; i < 8; ++i) {
            if (i < ctx->prev_turn_n) {
                ctx->prev_turn_blocks[i] = selected[i];
                ctx->prev_turn_gens[i]   = ctx->block_gen[selected[i]];
            } else {
                ctx->prev_turn_blocks[i] = -1;
                ctx->prev_turn_gens[i]   = 0U;
            }
        }
    }

    int64_t far_thresh = (ctx->cfg.rephase_recall_beyond > 0) ? ctx->cfg.rephase_recall_beyond : 16384;
    out_res->regime = is_peaked ? LLAMA_NOESIS_REGIME_PEAKED : LLAMA_NOESIS_REGIME_FLAT_HYBRID;
    out_res->abstained = false;
    out_res->used_turn_continuity = used_cont;
    out_res->delta5 = delta5;
    out_res->k_slots_cap = is_peaked
        ? std::min(ctx->cfg.recall_slots, std::max(ctx->P, static_cast<int32_t>(selected.size()) * ctx->P))
        : ctx->cfg.recall_slots;
    out_res->forced_max_frac = is_peaked ? 1.0f : ((t0 <= far_thresh) ? 0.75f : 0.80f);
    out_res->n_blocks = std::min<int32_t>(64, static_cast<int32_t>(selected.size()));
    for (int32_t i = 0; i < out_res->n_blocks; ++i) {
        out_res->blocks[i] = selected[i];
        out_res->tiers[i]  = ctx->block_tier[selected[i]];
    }
    ctx->last_abstained = false;
    ctx->last_regime = out_res->regime;
    ctx->last_used_continuity = used_cont;
    ctx->last_route_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
}

int32_t llama_noesis_halo_gather_blocks_kv_epoch(
        const llama_noesis_halo_ctx * ctx,
        int32_t layer_idx,
        int32_t head_idx,
        const int32_t * block_ids,
        int32_t n_blocks,
        int64_t t0_logical,
        int64_t pos_epoch_offset,
        int32_t max_slots,
        float * out_k,
        float * out_v,
        float * out_log_m,
        int64_t * out_pos) {
    if (!ctx || !block_ids || n_blocks <= 0 || max_slots <= 0) return 0;
    const int32_t P = ctx->P, Dh = ctx->Dh;
    const int32_t eff_sink = llama_noesis_halo_effective_sink_size(&ctx->cfg);
    const int64_t t0_phys = t0_logical - pos_epoch_offset;
    struct SlotRef { int32_t b; int32_t s; int64_t pos; };
    std::vector<SlotRef> refs;
    refs.reserve(std::min(max_slots, n_blocks * P));
    for (int32_t i = 0; i < n_blocks; ++i) {
        int32_t b = block_ids[i];
        if (b < 0 || b >= ctx->n_tot || !ctx->block_valid[b] || ctx->block_state[b] == LLAMA_NOESIS_STATE_REVOKED) continue;
        for (int32_t s = 0; s < P && static_cast<int32_t>(refs.size()) < max_slots; ++s) {
            refs.push_back({b, s, ctx->slot_pos[static_cast<size_t>(b) * P + s]});
        }
    }
    std::stable_sort(refs.begin(), refs.end(), [](const SlotRef & a, const SlotRef & b) { return a.pos < b.pos; });
    int32_t n_out = static_cast<int32_t>(refs.size());
    for (int32_t i = 0; i < n_out; ++i) {
        int32_t b = refs[i].b, s = refs[i].s;
        const int8_t * kq  = ctx->k_q.data()  + ctx->kv_blk_off(layer_idx, head_idx, b) + static_cast<size_t>(s) * Dh;
        const float  * ks  = ctx->k_s.data()  + ctx->ks_blk_off(layer_idx, head_idx, b);
        const float  * kzp = ctx->k_zp.data() + ctx->ks_blk_off(layer_idx, head_idx, b);
        const int8_t * vq  = ctx->v_q.data()  + ctx->kv_blk_off(layer_idx, head_idx, b) + static_cast<size_t>(s) * Dh;
        float vsc = ctx->v_s[ctx->vs_blk_off(layer_idx, head_idx, b) + s];
        float vz  = ctx->v_zp[ctx->vs_blk_off(layer_idx, head_idx, b) + s];
        float * kd = out_k + static_cast<size_t>(i) * Dh;
        float * vd = out_v + static_cast<size_t>(i) * Dh;
        for (int32_t d = 0; d < Dh; ++d) {
            kd[d] = static_cast<float>(kq[d]) * ks[d] + kzp[d];
            vd[d] = static_cast<float>(vq[d]) * vsc + vz;
        }
        if (out_log_m) out_log_m[i] = ctx->slot_log_m[static_cast<size_t>(b) * P + s];

        int64_t p_log = refs[i].pos;
        int64_t p_phys = p_log - pos_epoch_offset;
        const bool need_rephase = (ctx->cfg.rephase_recall_beyond > 0 && (t0_logical - p_log) > ctx->cfg.rephase_recall_beyond)
                               || (p_phys < static_cast<int64_t>(eff_sink));
        int64_t target_phys = need_rephase
            ? std::max<int64_t>(eff_sink, t0_phys - ctx->cfg.window_size - (n_out - i))
            : p_phys;
        if (!ctx->inv_freq_f64.empty()) {
            int64_t delta_pos = target_phys - p_log;
            if (delta_pos != 0) {
                rotate_key_fp64(kd, Dh, ctx->rotary_dim, ctx->inv_freq_f64.data(), delta_pos, ctx->cfg.rope_interleaved);
            }
        }
        if (out_pos) {
            out_pos[i] = (pos_epoch_offset == 0 && !need_rephase) ? p_log : target_phys;
        }
    }
    return n_out;
}

int32_t llama_noesis_halo_gather_blocks_kv(
        const llama_noesis_halo_ctx * ctx,
        int32_t layer_idx,
        int32_t head_idx,
        const int32_t * block_ids,
        int32_t n_blocks,
        int64_t t0,
        int32_t max_slots,
        float * out_k,
        float * out_v,
        float * out_log_m,
        int64_t * out_pos) {
    return llama_noesis_halo_gather_blocks_kv_epoch(
        ctx, layer_idx, head_idx, block_ids, n_blocks, t0, 0, max_slots,
        out_k, out_v, out_log_m, out_pos);
}

void llama_noesis_halo_inject_log_mult_mask_f32(
        float * attn_mask,
        int32_t n_q,
        int32_t kv_len,
        int32_t recall_offset,
        const float * log_m,
        int32_t recall_len) {
    if (!attn_mask || !log_m || recall_len <= 0) return;
    for (int32_t q = 0; q < n_q; ++q) {
        float * row = attn_mask + static_cast<size_t>(q) * kv_len;
        for (int32_t r = 0; r < recall_len; ++r) {
            int32_t c = recall_offset + r;
            if (c < 0 || c >= kv_len) continue;
            // NaN-safe: only add +log(m_r) to unmasked valid entries (> -1e20)
            if (std::isfinite(row[c]) && row[c] > -1e20f) {
                row[c] += log_m[r];
            }
        }
    }
}

int32_t llama_noesis_halo_revoke(llama_noesis_halo_ctx * ctx, const char * entity_utf8) {
    if (!ctx || !entity_utf8) return 0;
    std::string target = to_lower_ascii(std::string(entity_utf8));
    auto ids = extract_identifiers(std::string(entity_utf8), false);
    int32_t cnt = 0;
    std::vector<BoundedDict::Posting> posts;
    for (const auto & e : ids) {
        if (e.spec < 1.0f) continue;
        ctx->dict.query_postings(hash_str_key(e.norm, 2), ctx->block_gen.data(), ctx->block_state.data(), posts);
        for (const auto & p : posts) {
            if (p.blk >= 0 && p.blk < ctx->n_tot && ctx->block_state[p.blk] != LLAMA_NOESIS_STATE_REVOKED) {
                ctx->block_state[p.blk] = LLAMA_NOESIS_STATE_REVOKED;
                cnt++;
            }
        }
    }
    for (int32_t b = 0; b < ctx->n_tot; ++b) {
        if (!ctx->block_valid[b] || ctx->block_state[b] == LLAMA_NOESIS_STATE_REVOKED) continue;
        std::string bt = to_lower_ascii(std::string(ctx->blk_text_ptr(b)));
        bool hit = (!target.empty() && bt.find(target) != std::string::npos);
        if (!hit && !ids.empty()) {
            for (const auto & e : ids) {
                if (bt.find(e.norm) != std::string::npos) { hit = true; break; }
            }
        }
        if (hit) {
            ctx->block_state[b] = LLAMA_NOESIS_STATE_REVOKED;
            cnt++;
        }
    }
    return cnt;
}

llama_noesis_halo_metrics llama_noesis_halo_get_metrics(const llama_noesis_halo_ctx * ctx) {
    llama_noesis_halo_metrics m{};
    if (!ctx) return m;
    m.host_bytes = ctx->compute_host_bytes();
    // Estimate Tier-0 GPU KV (BF16/FP16: [Sink + Recall + Window] * 2 * Hkv * Dh * 2B * L_g)
    size_t gpu_slots = static_cast<size_t>(ctx->cfg.sink_size + ctx->cfg.recall_slots + ctx->cfg.window_size);
    m.gpu_kv_est_bytes = static_cast<size_t>(ctx->L_g) * gpu_slots * 2ULL * ctx->Hkv * ctx->Dh * 2ULL;
    m.committed_evicted_tokens = ctx->committed_evicted_tokens;
    m.sealed_pages_total = ctx->sealed_pages_total;
    m.r_cnt = ctx->r_cnt;
    m.m_cnt = ctx->m_cnt;
    m.l_cnt = ctx->l_cnt;
    m.d_cnt = ctx->d_cnt;
    m.xl_cnt = ctx->xl_cnt;
    m.d_p0_cnt = ctx->d_p0_cnt;
    m.d_p1_cnt = ctx->d_p1_cnt;
    m.p0_pages_total = ctx->p0_pages_total;
    m.p1_pages_total = ctx->p1_pages_total;
    m.p3_pages_total = ctx->p3_pages_total;
    m.turn_idx = ctx->turn_idx;
    m.last_route_ms = ctx->last_route_ms;
    m.last_regime = ctx->last_regime;
    m.last_abstained = ctx->last_abstained;
    m.last_used_continuity = ctx->last_used_continuity;
    m.gist_encoder_attached = ctx->has_gist_encoder;
    m.gist_d_vec = ctx->has_gist_encoder ? ctx->gist_d_vec : 0;
    m.page_size = ctx->P;
    m.sink_cap = llama_noesis_halo_effective_sink_size(&ctx->cfg);
    m.window_cap = ctx->cfg.window_size;
    m.recall_cap = ctx->cfg.recall_slots;
    m.r_cap = ctx->n_r;
    m.m_cap = ctx->n_m;
    m.l_cap = ctx->n_l;
    m.xl_cap = ctx->n_xl;
    m.d_cap = ctx->n_d;
    m.ep_cnt = ctx->ep_cnt;
    m.ep_cap = ctx->n_ep;
    int32_t dict_used = 0;
    for (uint64_t kh : ctx->dict.key_hash) {
        if (kh != 0ULL) {
            dict_used++;
        }
    }
    m.dict_keys_cnt = dict_used;
    m.dict_keys_cap = static_cast<int32_t>(ctx->dict.key_hash.size());
    return m;
}

static float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400U) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFU;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

static float bf16_bits_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

struct STTensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_start = 0;
    uint64_t off_end   = 0;
};

static bool parse_st_tensor_entry(const std::string & hdr, const std::string & key, STTensorInfo & out) {
    std::string needle = "\"" + key + "\"";
    size_t pos = hdr.find(needle);
    if (pos == std::string::npos) return false;
    size_t brace = hdr.find('{', pos + needle.size());
    if (brace == std::string::npos) return false;
    size_t end_brace = hdr.find('}', brace);
    if (end_brace == std::string::npos) return false;
    std::string obj = hdr.substr(brace, end_brace - brace + 1);

    // dtype
    size_t dp = obj.find("\"dtype\"");
    if (dp == std::string::npos) return false;
    size_t dq1 = obj.find('"', obj.find(':', dp) + 1);
    size_t dq2 = (dq1 == std::string::npos) ? std::string::npos : obj.find('"', dq1 + 1);
    if (dq2 == std::string::npos) return false;
    out.dtype = obj.substr(dq1 + 1, dq2 - dq1 - 1);

    // shape
    out.shape.clear();
    size_t sp = obj.find("\"shape\"");
    if (sp == std::string::npos) return false;
    size_t sb1 = obj.find('[', sp);
    size_t sb2 = (sb1 == std::string::npos) ? std::string::npos : obj.find(']', sb1);
    if (sb2 == std::string::npos) return false;
    {
        std::string sstr = obj.substr(sb1 + 1, sb2 - sb1 - 1);
        size_t i = 0;
        while (i < sstr.size()) {
            while (i < sstr.size() && !std::isdigit(static_cast<unsigned char>(sstr[i]))) ++i;
            if (i >= sstr.size()) break;
            int64_t val = 0;
            while (i < sstr.size() && std::isdigit(static_cast<unsigned char>(sstr[i]))) {
                val = val * 10 + (sstr[i] - '0');
                ++i;
            }
            out.shape.push_back(val);
        }
    }

    // data_offsets
    size_t op = obj.find("\"data_offsets\"");
    if (op == std::string::npos) return false;
    size_t ob1 = obj.find('[', op);
    size_t ob2 = (ob1 == std::string::npos) ? std::string::npos : obj.find(']', ob1);
    if (ob2 == std::string::npos) return false;
    std::string ostr = obj.substr(ob1 + 1, ob2 - ob1 - 1);
    std::vector<uint64_t> offs;
    size_t i = 0;
    while (i < ostr.size()) {
        while (i < ostr.size() && !std::isdigit(static_cast<unsigned char>(ostr[i]))) ++i;
        if (i >= ostr.size()) break;
        uint64_t val = 0;
        while (i < ostr.size() && std::isdigit(static_cast<unsigned char>(ostr[i]))) {
            val = val * 10ULL + static_cast<uint64_t>(ostr[i] - '0');
            ++i;
        }
        offs.push_back(val);
    }
    if (offs.size() != 2 || offs[1] < offs[0]) return false;
    out.off_start = offs[0];
    out.off_end   = offs[1];
    return true;
}

static bool read_st_tensor_f32(FILE * fp, uint64_t data_base, const STTensorInfo & ti, std::vector<float> & out) {
    uint64_t nbytes = ti.off_end - ti.off_start;
    int64_t numel = 1;
    for (int64_t s : ti.shape) numel *= s;
    if (numel <= 0) return false;
    uint64_t abs_off = data_base + ti.off_start;
#if defined(_WIN32)
    if (_fseeki64(fp, static_cast<int64_t>(abs_off), SEEK_SET) != 0) return false;
#else
    if (fseeko(fp, static_cast<off_t>(abs_off), SEEK_SET) != 0) return false;
#endif
    out.resize(static_cast<size_t>(numel));
    if (ti.dtype == "F32") {
        if (nbytes != static_cast<uint64_t>(numel) * 4ULL) return false;
        return std::fread(out.data(), 4, static_cast<size_t>(numel), fp) == static_cast<size_t>(numel);
    }
    if (ti.dtype == "F16" || ti.dtype == "BF16") {
        if (nbytes != static_cast<uint64_t>(numel) * 2ULL) return false;
        std::vector<uint16_t> raw(static_cast<size_t>(numel));
        if (std::fread(raw.data(), 2, static_cast<size_t>(numel), fp) != static_cast<size_t>(numel)) return false;
        bool is_bf = (ti.dtype == "BF16");
        for (size_t i = 0; i < raw.size(); ++i) {
            out[i] = is_bf ? bf16_bits_to_f32(raw[i]) : fp16_bits_to_f32(raw[i]);
        }
        return true;
    }
    return false;
}

bool llama_noesis_halo_set_gist_encoder(
        llama_noesis_halo_ctx * ctx,
        int32_t d_gist,
        int32_t d_mid,
        const float * mu_bg,
        const float * whiten_proj,
        const float * res_a,
        const float * res_b) {
    if (!ctx || d_gist <= 0 || d_mid <= 0 || !mu_bg || !whiten_proj || !res_a || !res_b) return false;
    ctx->has_gist_encoder = true;
    ctx->gist_d_vec = d_gist;
    ctx->gist_d_mid = d_mid;
    ctx->ep_d = d_gist;
    ctx->gist_mu_bg.assign(mu_bg, mu_bg + ctx->D);
    ctx->gist_whiten.assign(whiten_proj, whiten_proj + static_cast<size_t>(d_gist) * ctx->D);
    ctx->gist_res_a.assign(res_a, res_a + static_cast<size_t>(d_mid) * ctx->D);
    ctx->gist_res_b.assign(res_b, res_b + static_cast<size_t>(d_gist) * d_mid);
    ctx->tmp_gist_x.assign(ctx->D, 0.0f);
    ctx->tmp_gist_mid.assign(d_mid, 0.0f);

    // Resize fixed O(1) episode buffers once at attach time & reset episodes cleanly
    ctx->ep_gist.assign(static_cast<size_t>(ctx->n_ep) * ctx->ep_d, 0.0f);
    ctx->ep_dir.assign(static_cast<size_t>(ctx->n_ep) * ctx->ep_d, 0.0f);
    ctx->ep_head.assign(static_cast<size_t>(ctx->n_ep) * ctx->ep_d, 0.0f);
    ctx->ep_tail.assign(static_cast<size_t>(ctx->n_ep) * ctx->ep_d, 0.0f);
    ctx->ep_cur_sum.assign(ctx->ep_d, 0.0f);
    ctx->tmp_gist_p.assign(ctx->ep_d, 0.0f);
    ctx->tmp_q_gist.assign(ctx->ep_d, 0.0f);
    ctx->ep_cur = -1; ctx->ep_ptr = 0; ctx->ep_cnt = 0; ctx->ep_created_total = 0;
    std::fill(ctx->ep_valid.begin(), ctx->ep_valid.end(), static_cast<uint8_t>(0));
    return true;
}

bool llama_noesis_halo_load_gist_safetensors(
        llama_noesis_halo_ctx * ctx,
        const char * path) {
    if (!ctx || !path) return false;
    std::string spath(path);

    // If given a sharded `model.safetensors.index.json`, resolve the shard containing `noesis_halo_gist.whiten_proj.weight`
    if (spath.size() > 11 && spath.compare(spath.size() - 11, 11, ".index.json") == 0) {
        FILE * jfp = std::fopen(spath.c_str(), "rb");
        if (!jfp) return false;
        std::fseek(jfp, 0, SEEK_END);
        long jlen = std::ftell(jfp);
        std::fseek(jfp, 0, SEEK_SET);
        if (jlen <= 0 || jlen > 64L * 1024L * 1024L) { std::fclose(jfp); return false; }
        std::string jtxt(static_cast<size_t>(jlen), '\0');
        if (std::fread(&jtxt[0], 1, static_cast<size_t>(jlen), jfp) != static_cast<size_t>(jlen)) {
            std::fclose(jfp);
            return false;
        }
        std::fclose(jfp);
        size_t kp = jtxt.find("\"noesis_halo_gist.whiten_proj.weight\"");
        if (kp == std::string::npos) kp = jtxt.find("\"whiten_proj.weight\"");
        if (kp == std::string::npos) return false;
        size_t q1 = jtxt.find('"', jtxt.find(':', kp) + 1);
        size_t q2 = (q1 == std::string::npos) ? std::string::npos : jtxt.find('"', q1 + 1);
        if (q2 == std::string::npos) return false;
        std::string shard = jtxt.substr(q1 + 1, q2 - q1 - 1);
        size_t sep = spath.find_last_of("/\\");
        spath = (sep == std::string::npos) ? shard : (spath.substr(0, sep + 1) + shard);
    }

    FILE * fp = std::fopen(spath.c_str(), "rb");
    if (!fp) return false;
    uint8_t len_buf[8];
    if (std::fread(len_buf, 1, 8, fp) != 8) { std::fclose(fp); return false; }
    uint64_t hdr_len = 0;
    for (int i = 0; i < 8; ++i) hdr_len |= (static_cast<uint64_t>(len_buf[i]) << (8 * i));
    if (hdr_len == 0 || hdr_len > 64ULL * 1024ULL * 1024ULL) { std::fclose(fp); return false; }

    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    if (std::fread(&hdr[0], 1, static_cast<size_t>(hdr_len), fp) != static_cast<size_t>(hdr_len)) {
        std::fclose(fp);
        return false;
    }
    uint64_t data_base = 8ULL + hdr_len;

    const char * prefixes[2] = {"noesis_halo_gist.", ""};
    STTensorInfo ti_mu{}, ti_w{}, ti_ra{}, ti_rb{};
    bool found = false;
    for (const char * pfx : prefixes) {
        std::string p(pfx);
        if (parse_st_tensor_entry(hdr, p + "mu_bg", ti_mu) &&
            parse_st_tensor_entry(hdr, p + "whiten_proj.weight", ti_w) &&
            parse_st_tensor_entry(hdr, p + "res_a.weight", ti_ra) &&
            parse_st_tensor_entry(hdr, p + "res_b.weight", ti_rb)) {
            found = true;
            break;
        }
    }
    if (!found) { std::fclose(fp); return false; }
    if (ti_mu.shape.size() != 1 || ti_w.shape.size() != 2 || ti_ra.shape.size() != 2 || ti_rb.shape.size() != 2) {
        std::fclose(fp);
        return false;
    }
    int32_t d_in   = static_cast<int32_t>(ti_mu.shape[0]);
    int32_t d_gist = static_cast<int32_t>(ti_w.shape[0]);
    int32_t d_mid  = static_cast<int32_t>(ti_ra.shape[0]);
    if (d_in != ctx->D || ti_w.shape[1] != d_in || ti_ra.shape[1] != d_in ||
        ti_rb.shape[0] != d_gist || ti_rb.shape[1] != d_mid) {
        std::fclose(fp);
        return false;
    }

    std::vector<float> mu_bg, whiten, res_a, res_b;
    bool ok = read_st_tensor_f32(fp, data_base, ti_mu, mu_bg)
           && read_st_tensor_f32(fp, data_base, ti_w, whiten)
           && read_st_tensor_f32(fp, data_base, ti_ra, res_a)
           && read_st_tensor_f32(fp, data_base, ti_rb, res_b);
    std::fclose(fp);
    if (!ok) return false;
    return llama_noesis_halo_set_gist_encoder(ctx, d_gist, d_mid, mu_bg.data(), whiten.data(), res_a.data(), res_b.data());
}

int32_t llama_noesis_halo_project_gist(
        const llama_noesis_halo_ctx * ctx,
        const float * h_raw,
        float * out_g,
        int32_t max_out) {
    if (!ctx || !h_raw || !out_g || max_out < ctx->ep_d) return 0;
    ctx->project_gist_vec(h_raw, out_g);
    return ctx->ep_d;
}

bool llama_noesis_halo_verify_invariants(const llama_noesis_halo_ctx * ctx) {
    if (!ctx) return false;
    if (!std::isfinite(ctx->hnorm_mean) || !std::isfinite(ctx->knorm_mean) || !std::isfinite(ctx->n_eff_pages)) {
        return false;
    }
    for (int32_t d = 0; d < ctx->D; ++d) {
        if (!std::isfinite(ctx->sem_mean[d])) return false;
    }
    for (int32_t b = 0; b < ctx->n_tot; ++b) {
        if (!ctx->block_valid[b]) continue;
        if (!std::isfinite(ctx->block_sal[b]) || !std::isfinite(ctx->block_hits_dec[b])) return false;
        int32_t expected_m = ctx->P;
        if (ctx->block_tier[b] == LLAMA_NOESIS_TIER_M)       expected_m = 4 * ctx->P;
        else if (ctx->block_tier[b] == LLAMA_NOESIS_TIER_L)  expected_m = 16 * ctx->P;
        else if (ctx->block_tier[b] == LLAMA_NOESIS_TIER_XL) expected_m = 64 * ctx->P;
        int32_t sum_m = 0;
        for (int32_t s = 0; s < ctx->P; ++s) {
            size_t si = static_cast<size_t>(b) * ctx->P + s;
            int32_t m = ctx->slot_mult[si];
            if (m < 1 || !std::isfinite(ctx->slot_log_m[si])) return false;
            sum_m += m;
        }
        if (sum_m != expected_m) return false;
    }
    return true;
}

} // extern "C"
