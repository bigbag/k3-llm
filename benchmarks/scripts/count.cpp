// Size a common document without loading either model's weights.
#include <llama.h>
#include <algorithm>
#include <iostream>
#include <string>

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model * models[2];
    for (int i = 0; i < 2; ++i) {
        models[i] = llama_model_load_from_file(argv[i + 1], params);
        if (!models[i]) return 1;
    }
    std::string line;
    while (std::getline(std::cin, line)) {
        int longest = 0;
        for (auto model : models) {
            int n = llama_tokenize(llama_model_get_vocab(model), line.data(), line.size(), nullptr, 0, false, false);
            if (n >= 0) return 1;
            longest = std::max(longest, -n);
        }
        std::cout << longest << std::endl;
    }
    for (auto model : models) llama_model_free(model);
    llama_backend_free();
}
