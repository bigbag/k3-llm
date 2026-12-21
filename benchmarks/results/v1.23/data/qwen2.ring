ggml-spacemit: num_cores=8, core_ids=8,9,10,11,12,13,14,15, arch_id=0xa064, vlen=128, shared_mem=393216, use_ime1=0, use_ime2=1
SPACEMIT_PERFER_CORE_ID is set, perferred core ids: 8,9,10,11,12,13,14,15
CPU_RISCV64_SPACEMIT: tcm is available, blk_size: 393216, blk_num: 8, is_fake_tcm: 0
CPU_RISCV64_SPACEMIT: num_cores: 16, num_perfer_cores: 8, perfer_core_arch_id: a064, exclude_main_thread: 0, use_ime1: 0, use_ime2: 1, mem_backend: HPAGE, cpu_mask: ff00, aicpu_id_offset: 8
NextN: verified drafts, 256 KV rows
SPACEMIT0 weights=1478185984 state=28970624 bytes kv=compact
executor load=1.758s
replay checks=102 drift=0 changed_logits=0 top_changes=0 first_position=0
greedy checks=17 exact
ring position=384 count=248320 expected=15 actual=15 rel_L2=0 max_abs=0
ring position=385 count=248320 expected=16 actual=16 rel_L2=0 max_abs=0
ring position=512 count=248320 expected=13870 actual=13870 rel_L2=0 max_abs=0
prompt cached=256
ring-restore position=257 count=248320 expected=2136 actual=2136 rel_L2=0 max_abs=0
ring-verify position=386 count=248320 expected=2136 actual=2136 rel_L2=0 max_abs=0
ring-verify position=387 count=248320 expected=11661 actual=11661 rel_L2=0 max_abs=0
ring-verify position=388 count=248320 expected=369 actual=369 rel_L2=0 max_abs=0
ring-verify position=389 count=248320 expected=3133 actual=3133 rel_L2=0 max_abs=0
device scratch=19042112 bytes
