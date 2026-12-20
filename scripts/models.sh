# Sourced by k3.sh. Filenames alone are ambiguous: the 2B MTP and non-MTP
# repositories publish different weights under the same name.
models=${K3_MODELS:-$root/models}
declare -A filename digest source
filename[omni]=d1-omni-600M-Q8_0.gguf
source[omni]=LiquidAI/d1-omni-600M-GGUF/resolve/8eb2d2a1c5404bba8a34a88bd8e159c242197d51
digest[omni]=cd94463f4cac9c700ec6750df8df005bb6846de410e159d1f5e985e1171693d3
filename[omni2]=d1-Omni-2B-Q4_K_M.gguf
source[omni2]=LiquidAI/d1-Omni-2B-GGUF/resolve/7caa4b216831f7bc2db635f1a8e996c4b0e2d2d7
digest[omni2]=a8baccfc10dbc5587da21a165c3a2fc97b8af8b0fea8dee85ee589e54eb2a21f
filename[d12]=d1-2B-Q4_K_M.gguf
source[d12]=LiquidAI/d1-2B-GGUF/resolve/929bede74eacc1f46df9785207e979717818c639
digest[d12]=cffbc50726df43a4e398253e160e3ea1f36ae9c8707082eabe1744016f97220a
filename[d1]=d1-3B-Q4_K_M.gguf
source[d1]=LiquidAI/d1-3B-GGUF/resolve/bb1e436ea78eb96a3f1acb6da865f70c2fbeb563
digest[d1]=16aff27ea2eefdc32b9897f43854a5d3170c1dc8dccb9c756905af30a4e22402
filename[lev]=lev-Q4_K_M.gguf
source[lev]=ggml-org/lev-GGUF/resolve/2ef3b3c3ab3defcab1058ab34cac52c467fa9304
digest[lev]=bff94af408cc9ea616dd2543abf77afacefeec27d32d635ebe0ed0eb7ccd7efe
filename[smol135]=SmolLM2-135M-Instruct-Q4_K_M.gguf
source[smol135]=bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c
digest[smol135]=2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d
filename[smol360]=SmolLM2-360M-Instruct-Q4_K_M.gguf
source[smol360]=bartowski/SmolLM2-360M-Instruct-GGUF/resolve/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec
digest[smol360]=2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2
filename[qwen06]=Qwen3-0.6B-Q4_K_M.gguf
source[qwen06]=unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b
digest[qwen06]=ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a
filename[qwen08]=Qwen3.5-0.8B-Q4_K_M.gguf
source[qwen08]=unsloth/Qwen3.5-0.8B-GGUF/resolve/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0
digest[qwen08]=bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517
filename[qwen2]=Qwen3.5-2B-UD-Q4_K_XL.gguf
source[qwen2]=unsloth/Qwen3.5-2B-MTP-GGUF/resolve/e05864f8066d874d5f85aaff007ae57a2a7d1efe
digest[qwen2]=9f7b15d04cf2d5878c8122a7c181dbc09f050cd66080ce3374576e734ccb0910
filename[qwen4]=Qwen3.5-4B-Q4_K_M.gguf
source[qwen4]=unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523
digest[qwen4]=00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4
filename[lfm350]=LFM2.5-350M-Q4_K_M.gguf
source[lfm350]=LiquidAI/LFM2.5-350M-GGUF/resolve/657e078c94084481950a2d555a941481f715536b
digest[lfm350]=7e6f72643caafc9a68256686638c4d7916f2cec76d1df478d4c3ddcd95a6aed4
filename[lfm12]=LFM2.5-1.2B-Instruct-Q6_K.gguf
source[lfm12]=LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/8ed288026e23958ad9dfa92d53ed773a8eee7125
digest[lfm12]=c5e895c191a066f6b26a8f09f10e94cdb799e579216f87df61a7e27beacd9a2b
filename[lfm8]=LFM2-8B-A1B-Q4_K_M.gguf
source[lfm8]=LiquidAI/LFM2-8B-A1B-GGUF/resolve/145e98524a2ed11d35a45e0080febcee063749b6
digest[lfm8]=d2185b22630fc68043dac7182f12e86e5ad14990229a90b6c9ad3f4421ddaf82
filename[lfm3]=LFM3-1.7B-Q4_K_M.gguf
source[lfm3]=LiquidAI/LFM3-1.7B-GGUF/resolve/cd0c74c575b5c416f3011b5b4c298077f26ca8c2
digest[lfm3]=3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4
filename[lfm26]=LFM2.5-2.6B-Q4_K_M.gguf
source[lfm26]=LiquidAI/LFM2.5-2.6B-GGUF/resolve/e7caca5d835a3901a8e0d63e94009429bafafdfc
digest[lfm26]=02a8b7e17487d326e46d68ce0ba24211e1b80a14c4cd0597fa73c1cd697f52ed
filename[cpm1]=MiniCPM5-1B-Q4_K_M.gguf
source[cpm1]=openbmb/MiniCPM5-1B-GGUF/resolve/5385560dd3e232bcc3577fd9442c332cad2facbd
digest[cpm1]=81b64d05a23b17b34c475f42b3e72fbde62d4b92cc34541f7a8031d0752deafa
filename[cpm15]=MiniCPM5-15B-A2.5B-Q4_K_M.gguf
source[cpm15]=openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/b88a7997e986940c7c55bb6f584ff73d2322ae66
digest[cpm15]=658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523
filename[cpm2]=MiniCPM5-2B-Q4_K_M.gguf
source[cpm2]=openbmb/MiniCPM5-2B-GGUF/resolve/8ad02b786ab81e33d465e1c80562640c55ab2877
digest[cpm2]=ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd
filename[nan3]=Nanbeige4.3-3B-Q4_K_M.gguf
source[nan3]=Nanbeige/Nanbeige4.3-3B-GGUF/resolve/fe50591c889c2beeb957f0bc39a9bec23783846f
digest[nan3]=13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8
filename[ocr]=MiniCPM-OCR-1_0-Q8_0.gguf
source[ocr]=openbmb/MiniCPM-OCR-1.0-gguf/resolve/0133ad8db635210441a55dcf421e25bfb9915142
digest[ocr]=791486a476bdacb48acb3f31aa3a18dbb5be87e723a4074bcd13a37d61c852e2
filename[ocr_projector]=mmproj-ocr-k3-q8.gguf
digest[ocr_projector]=1e89f132c524d3b5657b8345e61d80ac9f99e8b7f5d661525c5b6bf5b4b4ce85
declare -A projector=([mini]=projector [ocr]=ocr_projector)
filename[mini]=MiniCPM-V-4_7-1B-Q4_K_M.gguf
source[mini]=openbmb/MiniCPM-V-4.7-1B-gguf/resolve/e81247fa2eac0d99e43aeac55da199221959af15
digest[mini]=f18f594747e5317ab490cff9c06339c9cfb89acbe2f02ebc48a4e167bc23576d
filename[projector]=mmproj-minicpm-k3-q8.gguf
digest[projector]=345f3a236ad5dc7631486f96948679664e943d6c8c641ba7f551f99feb3f1010

verify_file() {
    local result
    result=$(openssl dgst -sha256 -r < "$1") || return 1
    if [[ ${result%% *} != "$2" ]]; then
        echo "SHA-256 mismatch: $1 (expected $2, got ${result%% *})" >&2
        return 1
    fi
}

# Flush the new file and request eviction of its clean pages before hashing.
# Reading dirty pages alone cannot catch corruption during writeback.
publish() {
    local path=$1 hash=$2
    sync -d "$path.part"
    dd if="$path.part" iflag=nocache count=0 status=none
    verify_file "$path.part" "$hash" || return 1
    mv "$path.part" "$path"
}

# Never replace an existing file with a different SHA.
obtain() {
    local path=$1 hash=$2 url=$3
    if [[ -f $path ]]; then
        verify_file "$path" "$hash"
    else
        curl -fLSs --retry 2 "$url" -o "$path.part"
        publish "$path" "$hash"
    fi
}

build_projector() {
    local target=$1 id=$2 converter=$build/minicpm-q8.cpp model original hash
    case $id in
        projector) model=mini; original=$build/mmproj-model-f16.gguf
            hash=fb9cc047a3cdad5317fd8433a4aeda2d22f00f02ca4bd93b34ad84165b25a900 ;;
        ocr_projector) model=ocr; original=$build/mmproj-model-f16-4x.gguf
            hash=ceed82261b3b1380c3165f8b37c10117a50093be1362cbfeeb692fa036444682 ;;
    esac
    [[ -f $llama/include/ggml.h ]] || { echo 'Run ./k3.sh build first' >&2; return 1; }
    obtain "$converter" 91f3918917f25fa2f8afd2bdfe814fd252a2f2adfbca187016a35cea5cadd49b \
        https://raw.githubusercontent.com/bigbag/llama-k3/9fcc263e61ff0f2b1eccbda654c3265265cae9cf/scripts/llama-k3/minicpm-q8.cpp
    obtain "$original" "$hash" "https://huggingface.co/${source[$model]}/${original##*/}"
    export LD_LIBRARY_PATH=$llama/lib:$spine/lib OMP_NUM_THREADS=8
    "${CXX:-g++}" -O3 -std=c++17 -fopenmp -I"$llama/include" "$converter" -L"$llama/lib" -lggml-base -o "$build/minicpm-q8"
    "$build/minicpm-q8" "$original" "$target.part"
    publish "$target" "${digest[$id]}"
}

catalog() {
    local op=$1 id path
    local -a selected
    case $2 in
        all) selected=("${!filename[@]}") ;;
        mini|ocr) selected=("$2" "${projector[$2]}") ;;
        *) [[ -v filename[$2] && $2 != *projector ]] || { echo "Unknown model: $2" >&2; return 2; }
           selected=("$2") ;;
    esac
    if [[ $op == models ]]; then
        mkdir -p "$models" "$build"
        exec 9>"$build/models.lock"
        flock 9
    fi
    for id in "${selected[@]}"; do
        path=$models/${filename[$id]}
        if [[ $op == verify || -e $path ]]; then
            verify_file "$path" "${digest[$id]}"
        elif [[ $id == *projector ]]; then
            build_projector "$path" "$id"
        else
            obtain "$path" "${digest[$id]}" "https://huggingface.co/${source[$id]}/${filename[$id]}"
        fi
        echo "$id: SHA-256 OK  $path"
    done
}
