// The input mark over the whole of the template engine: every builtin of every value type, and every string
// operator, rendered over input text, must leave each byte that came from input in an input part. Input text is
// made only of the letters q, z and j (either case), which no test template's own text contains, so a byte of
// them in the output came from input. A builtin that renders under no argument pattern is listed; the list must
// equal the one recorded below, so a builtin a release adds is either checked or reviewed. Exits 1 on a breach or
// on a changed list.
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"

#include "json.h"

#include <cstdio>
#include <set>
#include <string>
#include <vector>

using json = common_json;

namespace {

const json k_input = json::parse(R"({"x": "qzj qzj\nqzjq", "arr": ["qzj", "jzq"], "obj": {"qzjk": "qzjv", "jj": "zz"}, "n": 3})");

bool from_input(char c) { return c == 'q' || c == 'z' || c == 'j' || c == 'Q' || c == 'Z' || c == 'J'; }

struct outcome {
    bool rendered = false;
    std::string breach; // the first template part holding input text, empty when none
};

outcome render(const std::string & tmpl) {
    outcome o;
    try {
        jinja::lexer lexer;
        const auto program = jinja::parse_from_tokens(lexer.tokenize(tmpl));
        jinja::context ctx(tmpl);
        jinja::global_from_json(ctx, k_input, true);
        jinja::runtime runtime(ctx);
        const auto parts = jinja::runtime::gather_string_parts(runtime.execute(program));
        o.rendered = true;
        for (const auto & part : parts->val_str.parts) {
            if (part.is_input()) {
                continue;
            }
            for (const char c : part.val) {
                if (from_input(c)) {
                    o.breach = part.val;
                    return o;
                }
            }
        }
    } catch (...) {
        // an argument pattern the builtin does not take
    }
    return o;
}

// Argument patterns whose own text holds none of q, z, j.
const std::vector<std::string> k_args = {
    "", "()", "(' ')", "('a')", "('\\n')", "(1)", "(2)", "(true)", "(false)", "(x)", "(' ', 'a')", "('a', x)",
    "(' ', x)", "(1, 2)", "(0, 2, 1)", "(x, x)", "(arr)", "(obj)", "(n)", "('k')", "(attribute='k')", "(-1)",
};

int breaches = 0;

void check(const std::string & what, const std::string & tmpl, bool & any) {
    const outcome o = render(tmpl);
    if (!o.rendered) {
        return;
    }
    any = true;
    if (!o.breach.empty()) {
        ++breaches;
        std::printf("BREACH %s: %s -> template part \"%s\"\n", what.c_str(), tmpl.c_str(), o.breach.c_str());
    }
    // the result iterated as well: an array's items, an object's keys, a string's bytes
    const outcome it = render("{% for v in (" + tmpl.substr(3, tmpl.size() - 6) + ") %}{{ v }}{% endfor %}");
    if (it.rendered && !it.breach.empty()) {
        ++breaches;
        std::printf("BREACH %s (iterated): %s -> template part \"%s\"\n", what.c_str(), tmpl.c_str(), it.breach.c_str());
    }
}

}  // namespace

int main() {
    struct subject {
        const char * type;
        const char * expr;
        const jinja::func_builtins * builtins;
    };
    const std::vector<subject> subjects = {
        { "string", "x", &jinja::mk_val<jinja::value_string>("a")->get_builtins() },
        { "array", "arr", &jinja::mk_val<jinja::value_array>()->get_builtins() },
        { "object", "obj", &jinja::mk_val<jinja::value_object>()->get_builtins() },
        { "int", "n", &jinja::mk_val<jinja::value_int>(1)->get_builtins() },
        { "float", "(n / 2)", &jinja::mk_val<jinja::value_float>(1.5)->get_builtins() },
        { "bool", "true", &jinja::mk_val<jinja::value_bool>(true)->get_builtins() },
        { "none", "none", &jinja::mk_val<jinja::value_none>()->get_builtins() },
    };
    std::set<std::string> never;
    size_t walked = 0;
    for (const auto & s : subjects) {
        for (const auto & [name, fn] : *s.builtins) {
            (void) fn;
            ++walked;
            bool any = false;
            const std::string what = std::string(s.type) + "." + name;
            if (name.rfind("test_is_", 0) == 0) {
                const std::string test = name.substr(8);
                for (const auto & a : k_args) {
                    check(what, "{{ " + std::string(s.expr) + " is " + test + a + " }}", any);
                }
            } else {
                for (const auto & a : k_args) {
                    check(what, "{{ " + std::string(s.expr) + " | " + name + a + " }}", any);
                    if (!a.empty()) {
                        check(what, "{{ " + std::string(s.expr) + "." + name + a + " }}", any);
                    }
                }
            }
            if (!any) {
                never.insert(what);
            }
        }
    }
    for (const auto & [name, fn] : jinja::global_builtins()) {
        (void) fn;
        ++walked;
        bool any = false;
        const std::string what = "global." + name;
        for (const auto & a : k_args) {
            if (!a.empty()) {
                check(what, "{{ " + name + a + " }}", any);
            }
        }
        if (!any) {
            never.insert(what);
        }
    }
    // operators and statements that build or pass on strings
    const std::vector<std::string> ops = {
        "{{ x ~ '-' }}", "{{ '-' ~ x }}", "{{ x + '-' }}", "{{ x * 2 }}", "{{ x[1:3] }}", "{{ x[::2] }}", "{{ x[0] }}",
        "{{ x[-1] }}", "{{ arr[0] }}", "{{ obj['qzjk'] }}", "{{ obj.qzjk }}", "{{ arr }}", "{{ obj }}", "{{ x if true }}",
        "{{ (x ~ '') | trim }}", "{{ x | string }}", "{{ arr | first }}", "{{ arr | join(x) }}",
    };
    const std::vector<std::string> stmts = {
        "{% for c in x %}{{ c }}{% endfor %}", "{% set y = x %}{{ y }}", "{% set y %}{{ x }}{% endset %}{{ y }}",
        "{% macro m(v) %}{{ v }}{% endmacro %}{{ m(x) }}", "{% filter upper %}{{ x }}{% endfilter %}",
        "{% for k, v in obj.items() %}{{ k }}{{ v }}{% endfor %}", "{% for k in obj %}{{ k }}{% endfor %}",
        "{% for v in arr %}{{ v }}{% endfor %}", "{% for k, v in obj | dictsort %}{{ k }}{{ v }}{% endfor %}",
        "{% set ns = namespace(v=x) %}{{ ns.v }}", "{% for v in arr %}{{ loop.index }}{{ v }}{% endfor %}",
        "{{ dict(a=x).a }}", "{% for v in [x] %}{{ v }}{% endfor %}",
    };
    size_t ran = 0;
    for (const auto & t : ops) {
        bool any = false;
        check("operator", t, any);
        ran += any;
        if (!any) {
            std::printf("NOT RENDERED operator: %s\n", t.c_str());
        }
    }
    for (const auto & t : stmts) {
        const outcome o = render(t);
        ran += o.rendered;
        if (!o.rendered) {
            std::printf("NOT RENDERED statement: %s\n", t.c_str());
        } else if (!o.breach.empty()) {
            ++breaches;
            std::printf("BREACH statement: %s -> template part \"%s\"\n", t.c_str(), o.breach.c_str());
        }
    }
    // builtins no argument pattern renders: each reviewed, none of them able to return input text
    const std::set<std::string> expected_never = {
#include "jinja-marks-never.inc"
    };
    for (const auto & n : never) {
        std::printf("never rendered: %s%s\n", n.c_str(), expected_never.count(n) ? "" : "  (NOT REVIEWED)");
    }
    bool same = never == expected_never;
    for (const auto & n : expected_never) {
        if (!never.count(n)) {
            std::printf("reviewed as never rendered, now renders: %s\n", n.c_str());
        }
    }
    std::printf("summary: %zu builtins walked, %zu never rendered, %zu of %zu operators and statements rendered, %d breaches, list %s\n",
                walked, never.size(), ran, ops.size() + stmts.size(), breaches, same ? "as reviewed" : "CHANGED");
    return breaches == 0 && same ? 0 : 1;
}
