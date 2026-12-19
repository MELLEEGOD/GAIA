"""Forced residual diagnostic on the exact saved evaluation IDs."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import json,re,hashlib,gc,argparse
from time import perf_counter
from statistics import median
import torch
import torch.nn.functional as F
import pyarrow.parquet as pq
from transformers import AutoModelForCausalLM,AutoTokenizer
from benchmarks.eval_formal_suite import score_case,evaluate_python
from moe2council.expert_sheet import ExpertSheet,SheetSlicePlan
from moe2council.modular_ring import ActiveRing,ModularFFN
from moe2council.generation_kernel import LiveAdaptedQwenKernel,greedy_generate_stream

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scales', type=float, nargs='+')
    parser.add_argument('--output', type=Path, default=ROOT/'local_outputs/forced_routing_diagnostic.json')
    parser.add_argument('--sheet', type=Path)
    parser.add_argument('--learned', action='store_true')
    args=parser.parse_args()
    prior=json.loads((ROOT/'local_outputs/final_sheet_rtx2060_eval.json').read_text(encoding='utf-8'))
    sheet_path=args.sheet or ROOT/'local_checkpoints/final.sheet'
    if not args.sheet:
        assert hashlib.sha256(sheet_path.read_bytes()).hexdigest()==prior['sheet_sha256']
    suites={}
    for name in ('gsm8k','humaneval'):
        rows={r['id']:r for r in map(json.loads,(ROOT/f'local_datasets/{name}.jsonl').read_text(encoding='utf-8').splitlines())}
        suites[name]=[rows[i] for i in prior['datasets'][name]['ids']]
    mbpp={f"mbpp/validation/{r['task_id']}":r for r in pq.read_table(ROOT/'local_datasets/sources/mbpp/validation.parquet').to_pylist()}
    suites['mbpp']=[]
    for id in prior['datasets']['mbpp']['ids']:
        r=mbpp[id]
        # Reuse the bounded Python scorer with a check function containing all MBPP assertions.
        tests='def check(candidate):\n'+''.join('    '+line+'\n' for line in r['test_list'])
        suites['mbpp'].append(dict(id=id,prompt='Implement a Python solution matching these tests. Output only Python code.\n'+r['text']+'\nTests:\n'+'\n'.join(r['test_list']),test=tests,entry_point='_mbpp_unused',setup=r.get('test_setup_code') or ''))
    torch.set_num_threads(1); torch.manual_seed(42)
    assert 'RTX 2060' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.75)
    model=AutoModelForCausalLM.from_pretrained(prior['model'],cache_dir=ROOT/'.model-cache/hub',local_files_only=True,torch_dtype=torch.float16,attn_implementation='sdpa').cuda().eval()
    tok=AutoTokenizer.from_pretrained(prior['model'],cache_dir=ROOT/'.model-cache/hub',local_files_only=True)
    prepared={s:[(r,tok.apply_chat_template([dict(role='user',content=r['prompt'])],add_generation_prompt=True,return_tensors='pt').cuda()) for r in rows] for s,rows in suites.items()}
    count=prior['settings']['max_new_tokens']; capacity=((max(ids.shape[1] for rows in prepared.values() for _,ids in rows)+count+15)//16)*16
    def forced(self,x):
        if args.learned:
            return original(self,x)
        cell=self.cells[0]
        hidden=F.silu(F.linear(x,cell['gate_proj']))*F.linear(x,cell['up_proj'])
        return self.anchor(x)+F.linear(hidden,cell['down_proj'])*self.residual_multiplier
    original=ModularFFN.forward; ModularFFN.forward=forced
    output=args.output
    report=dict(sheet_sha256=hashlib.sha256(sheet_path.read_bytes()).hexdigest(),learned_gates=args.learned,settings=prior['settings'],cases={},summary={})
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream),torch.inference_mode():
        sheet=ExpertSheet.load(sheet_path,pin_memory=True)
        schedule=([(s,e,scale) for scale in args.scales for s,e in [('gsm8k',0),('humaneval',1),('mbpp',1)]] if args.scales else [('gsm8k',0,1.),('humaneval',1,1.),('mbpp',1,1.),('humaneval',1,.5)])
        if args.learned:
            schedule=[(s,e,1.) for s,e in [('gsm8k',0),('humaneval',1),('mbpp',1)]]
        for suite,expert,multiplier in schedule:
            key=f'{suite}_learned' if args.learned else f'{suite}_expert{expert}_scale{multiplier}'
            ring=ActiveRing(sheet,slots=2 if args.learned else 1,device='cuda')
            ring.materialize_ring([SheetSlicePlan.column(sheet.spec,e) for e in range(sheet.spec.experts)] if args.learned else SheetSlicePlan.column(sheet.spec,expert))
            kernel=LiveAdaptedQwenKernel(model,capacity=capacity,regions=1,backend='native'); kernel.attach_modular_ring(ring)
            for _,_,module in kernel.modular_replacements: module.residual_multiplier=multiplier
            rows=[]; torch.cuda.reset_peak_memory_stats()
            with kernel:
                kernel.prepare_decode_graphs()
                for n,(case,ids) in enumerate(prepared[suite],1):
                    times=[]; tokens=[]; start=perf_counter()
                    for token in greedy_generate_stream(model,ids,kernel,max_new_tokens=count,eos_token_ids=(tok.eos_token_id,)):
                        tokens.append(token); times.append(perf_counter()-start)
                    text=tok.decode(tokens,skip_special_tokens=True)
                    if suite=='mbpp':
                        m=re.search(r'```(?:python)?\s*\n(.*?)```',text,re.S); code=m[1] if m else text
                        # Defining the dummy entry point keeps scorer from prepending the prompt.
                        code=case['setup']+'\n'+code+'\ndef _mbpp_unused(): pass\n'
                        scores=evaluate_python(code,case)
                    else: scores=score_case(suite,text,case)
                    rows.append(dict(id=case['id'],scores=scores,response=text,tokens=len(tokens),steady_tokens_per_second=(len(tokens)-1)/(times[-1]-times[0]) if len(times)>1 else None))
                    kernel.reset_session_state()
                    if n%10==0: print(key,n,flush=True)
                peak=torch.cuda.max_memory_reserved()
            ring.close(); del kernel,ring; gc.collect(); torch.cuda.empty_cache()
            report['cases'][key]=rows
            report['summary'][key]=dict(passed=sum(r['scores']['passed'] for r in rows),total=len(rows),pass_at_1=sum(r['scores']['passed'] for r in rows)/len(rows),median_tokens_per_second=median(r['steady_tokens_per_second'] for r in rows if r['steady_tokens_per_second']),peak_reserved_bytes=peak)
            output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8'); print(report['summary'][key],flush=True)
    ModularFFN.forward=original
if __name__=='__main__': main()
