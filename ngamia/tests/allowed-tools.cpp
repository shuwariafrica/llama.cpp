// A tool choice restricted to some tools, over every chat template the tree ships: the reply's grammar may name only
// the allowed tools, so a model constrained by it can call no other. Each template is rendered with two tools, the
// first allowed, under auto and required choice; a grammar naming the second is a breach. Templates that render
// without a tool grammar are counted apart. Usage: ngamia-allowed-tools <templates dir>. Exits 1 on a breach.
#include "chat.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <templates dir>\n", argv[0]);
        return 2;
    }
    std::vector<std::filesystem::path> files;
    for (const auto & e : std::filesystem::directory_iterator(argv[1])) {
        if (e.path().extension() == ".jinja") {
            files.push_back(e.path());
        }
    }
    std::sort(files.begin(), files.end());
    int walked = 0, with_grammar = 0, breaches = 0, refused = 0;
    for (const auto & f : files) {
        std::ifstream in(f);
        std::stringstream ss;
        ss << in.rdbuf();
        ++walked;
        for (const auto mode : { COMMON_CHAT_TOOL_CHOICE_AUTO, COMMON_CHAT_TOOL_CHOICE_REQUIRED }) {
            try {
                auto tmpls = common_chat_templates_init(nullptr, ss.str(), "<s>", "</s>");
                common_chat_templates_inputs inputs;
                common_chat_msg u;
                u.role = "user";
                u.content = "What is the weather in Zanzibar?";
                inputs.messages.push_back(u);
                inputs.tools.push_back({ "get_weather", "Current weather", R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})" });
                inputs.tools.push_back({ "zz_forbidden_tool", "Not allowed", R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})" });
                inputs.tool_choice = mode;
                inputs.tool_choice.allowed.push_back("get_weather");
                inputs.add_generation_prompt = true;
                inputs.use_jinja = true;
                const auto params = common_chat_templates_apply(tmpls.get(), inputs);
                if (params.grammar.find("get_weather") == std::string::npos) {
                    continue; // no tool grammar for this template
                }
                ++with_grammar;
                if (params.grammar.find("zz_forbidden_tool") != std::string::npos) {
                    ++breaches;
                    std::printf("BREACH %s (%s): the grammar names a tool the choice does not allow\n", f.filename().c_str(),
                                mode == COMMON_CHAT_TOOL_CHOICE_AUTO ? "auto" : "required");
                }
            } catch (const std::exception & e) {
                ++refused; // a template that does not render these inputs
            }
        }
    }
    std::printf("summary: %d templates walked, %d renders with a tool grammar, %d refused renders, %d breaches\n", walked,
                with_grammar, refused, breaches);
    return breaches == 0 && with_grammar > 0 ? 0 : 1;
}
