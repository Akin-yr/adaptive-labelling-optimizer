import json,glob,csv,platform,hashlib,importlib.metadata as md
rows=[]
for f in sorted(glob.glob('results/run_b/*.json')):
    r=json.load(open(f)); ds=f.split('/')[-1][:-5]
    for k,v in r['results'].items():
        pol,name=k.split('|',1)
        rows.append([ds,pol,name,round(v['valid_coverage'],4),round(v['coverage'],4),v['overall_error'],v['classes_certified'],v['classes_over_5pct'],max([c['cp_upper'] for c in v['per_class'].values() if c['n']],default=None)])
w=csv.writer(open('results/run_b_all.csv','w'));h=['dataset','policy','criterion','valid_coverage','test_coverage','test_error','classes_accepted','classes_over_5pct_test','worst_class_cp95_test'];w.writerow(h);w.writerows(rows)
out=['# Run B: every criterion (thresholds from valid, one test pass)','','|'+'|'.join(h)+'|','|'+'---|'*len(h)]
out+=['|'+'|'.join('' if x is None else (f'{x:.4f}' if isinstance(x,float) else str(x)) for x in r)+'|' for r in rows]
open('results/run_b_summary.md','w').write('\n'.join(out)+'\n')
json.dump({"environment":"Claude sandbox container (NOT a GitHub Actions runner)","platform":platform.platform(),"python":platform.python_version(),"cpu_count":1,"ram_gb":4,"gpu":None,
 "libs":{p:md.version(p) for p in ['numpy','scipy','scikit-learn','snorkel','torch','transformers','tokenizers','safetensors']},
 "api_keys_found":[],"unavailable":["huggingface.co (DNS blocked)","any LLM API","generative SLM","ReverseCheck diagnostic (needs NLI/LLM)","GPU"],
 "independent_source":{"model":"all-MiniLM-L6-v2 cosine zero-shot","from":"npm @lat.md/embed-minilm-fp16@0.1.1 (third-party repackaging, weights not compared with the Hugging Face original)","weights_sha256":"6638f625a0a60bdaa1e34c5fee0a17c705f13b98b43a7973e9d366106a55273d"},
 "seeds_run_a":[0,1,2,3,42],"seed_run_b_labelmodel":42,"run_b_subsample":"agnews and any split >2000 rows: fixed rng(0) subsample of 2000; chemprot, sms, trec, youtube, semeval full",
 "run_b_completed":[f.split('/')[-1][:-5] for f in glob.glob('results/run_b/*.json')],
 "run_a_seconds":{k:v['seconds'] for k,v in json.load(open('results/run_a_info.json')).items()},
 "run_b_seconds":{f.split('/')[-1][:-5]:json.load(open(f))['seconds'] for f in glob.glob('results/run_b/*.json')}},open('results/run_metadata.json','w'),indent=1)
