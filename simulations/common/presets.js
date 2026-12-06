// Hardware and model presets for the module-21 simulations.
// Every number is DENSE (no 2:4 sparsity). Bandwidths are per GPU, per direction.
// Sources and the date they were checked are in SOURCES at the bottom.

export const GPUS = {
  'A100-80G': {
    name: 'NVIDIA A100 80GB SXM', hbmGB: 80, hbmTBs: 2.039,
    tflops: { bf16: 312, fp8: null, fp4: null },
    scaleUpGBs: 300, domain: 8, nicGBs: 25, tdpW: 400, defaultPriceHr: 1.6,
  },
  'H100-SXM': {
    name: 'NVIDIA H100 SXM 80GB', hbmGB: 80, hbmTBs: 3.35,
    tflops: { bf16: 989, fp8: 1979, fp4: null },
    scaleUpGBs: 450, domain: 8, nicGBs: 50, tdpW: 700, defaultPriceHr: 2.5,
  },
  'H200-SXM': {
    name: 'NVIDIA H200 SXM 141GB', hbmGB: 141, hbmTBs: 4.8,
    tflops: { bf16: 989, fp8: 1979, fp4: null },
    scaleUpGBs: 450, domain: 8, nicGBs: 50, tdpW: 700, defaultPriceHr: 3.5,
  },
  'B200-HGX': {
    name: 'NVIDIA B200 (HGX, 8-GPU)', hbmGB: 180, hbmTBs: 8.0,
    tflops: { bf16: 2250, fp8: 4500, fp4: 9000 },
    scaleUpGBs: 900, domain: 8, nicGBs: 50, tdpW: 1000, defaultPriceHr: 5.0,
  },
  'GB200-NVL72': {
    name: 'NVIDIA GB200 NVL72 (per GPU)', hbmGB: 186, hbmTBs: 8.0,
    tflops: { bf16: 2500, fp8: 5000, fp4: 10000 },
    scaleUpGBs: 900, domain: 72, nicGBs: 50, tdpW: 1200, defaultPriceHr: 6.0,
  },
  'GB300-NVL72': {
    name: 'NVIDIA GB300 NVL72 (per GPU)', hbmGB: 279, hbmTBs: 8.0,
    tflops: { bf16: 2500, fp8: 5000, fp4: 15000 },
    scaleUpGBs: 900, domain: 72, nicGBs: 100, tdpW: 1400, defaultPriceHr: 7.0,
  },
  'MI300X': {
    name: 'AMD Instinct MI300X', hbmGB: 192, hbmTBs: 5.3,
    tflops: { bf16: 1307, fp8: 2615, fp4: null },
    scaleUpGBs: 448, domain: 8, nicGBs: 50, tdpW: 750, defaultPriceHr: 2.5,
  },
  'MI355X': {
    name: 'AMD Instinct MI355X', hbmGB: 288, hbmTBs: 8.0,
    tflops: { bf16: 2500, fp8: 5000, fp4: 10000 },
    scaleUpGBs: 512, domain: 8, nicGBs: 50, tdpW: 1400, defaultPriceHr: 4.5,
  },
};

// Transformer configs from the models' published config.json files.
// headDim is explicit because a*d does not always equal hidden (Qwen3).
// MoE: experts = routed experts per MoE layer, topK routed per token, shared = shared experts,
// expertFfn = intermediate size of one expert, firstDense = leading dense layers.
// MLA (DeepSeek): attention params and KV cache use the latent dims instead of kvHeads*headDim.
export const MODELS = {
  'llama3-8b': {
    name: 'Llama 3.1 8B', layers: 32, hidden: 4096, heads: 32, kvHeads: 8, headDim: 128,
    ffn: 14336, vocab: 128256, swiglu: true, tied: false,
  },
  'llama3-70b': {
    name: 'Llama 3.1 70B', layers: 80, hidden: 8192, heads: 64, kvHeads: 8, headDim: 128,
    ffn: 28672, vocab: 128256, swiglu: true, tied: false,
  },
  'llama3-405b': {
    name: 'Llama 3.1 405B', layers: 126, hidden: 16384, heads: 128, kvHeads: 8, headDim: 128,
    ffn: 53248, vocab: 128256, swiglu: true, tied: false,
  },
  'gpt3-175b': {
    name: 'GPT-3 175B (MHA, GELU)', layers: 96, hidden: 12288, heads: 96, kvHeads: 96, headDim: 128,
    ffn: 49152, vocab: 50257, swiglu: false, tied: true,
  },
  'qwen3-30b-a3b': {
    name: 'Qwen3 30B-A3B (MoE)', layers: 48, hidden: 2048, heads: 32, kvHeads: 4, headDim: 128,
    ffn: 6144, vocab: 151936, swiglu: true, tied: false,
    moe: { experts: 128, topK: 8, shared: 0, expertFfn: 768, firstDense: 0 },
  },
  'qwen3-235b-a22b': {
    name: 'Qwen3 235B-A22B (MoE)', layers: 94, hidden: 4096, heads: 64, kvHeads: 4, headDim: 128,
    ffn: 12288, vocab: 151936, swiglu: true, tied: false,
    moe: { experts: 128, topK: 8, shared: 0, expertFfn: 1536, firstDense: 0 },
  },
  'deepseek-v3': {
    name: 'DeepSeek-V3 671B-A37B (MoE, MLA)', layers: 61, hidden: 7168, heads: 128, kvHeads: 128, headDim: 192,
    ffn: 18432, vocab: 129280, swiglu: true, tied: false,
    moe: { experts: 256, topK: 8, shared: 1, expertFfn: 2048, firstDense: 3 },
    mla: { qLoraRank: 1536, kvLoraRank: 512, ropeDim: 64, nopeDim: 128, vDim: 128 },
  },
};

export const SOURCES = {
  checked: '2026-12-06',
  gpus: [
    ['NVIDIA A100 datasheet', 'https://www.nvidia.com/en-us/data-center/a100/'],
    ['NVIDIA H100 datasheet', 'https://www.nvidia.com/en-us/data-center/h100/'],
    ['NVIDIA H200 datasheet', 'https://www.nvidia.com/en-us/data-center/h200/'],
    ['NVIDIA HGX B200 / B300', 'https://www.nvidia.com/en-us/data-center/hgx/'],
    ['NVIDIA GB200 NVL72', 'https://www.nvidia.com/en-us/data-center/gb200-nvl72/'],
    ['NVIDIA GB300 NVL72', 'https://www.nvidia.com/en-us/data-center/gb300-nvl72/'],
    ['AMD MI300X (ROCm arch docs)', 'https://rocm.docs.amd.com/en/docs-7.2.3/conceptual/gpu-arch/mi300.html'],
    ['AMD MI355X (ROCm arch specs)', 'https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi350.html'],
    ['NVIDIA Blackwell Ultra per-GPU table', 'https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era'],
    ['NCCL bus bandwidth (nccl-tests PERFORMANCE.md)', 'https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md'],
  ],
  models: [
    ['Llama 3 herd of models (arXiv 2407.21783)', 'https://arxiv.org/abs/2407.21783'],
    ['DeepSeek-V3 technical report (arXiv 2412.19437)', 'https://arxiv.org/abs/2412.19437'],
    ['Qwen3 technical report (arXiv 2505.09388)', 'https://arxiv.org/abs/2505.09388'],
  ],
};
