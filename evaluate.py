"""Baseline retrieval evaluation. Computes Recall@K and MRR using page labels."""
import json
from rag import initialise, retrieve_hybrid_results, CHUNK_METADATA

def main():
    model,index,chunks=initialise()
    cases=json.loads(open("evaluation/golden_questions.json",encoding="utf-8").read())
    hits=0; reciprocal=[]
    for case in cases:
        results=retrieve_hybrid_results(case["question"],model,index,chunks,top_k=5,metadata=CHUNK_METADATA)
        ranks=[i for i,r in enumerate(results,1) if r.get("metadata",{}).get("page")==case["expected_page"]]
        hit=bool(ranks); hits+=hit; reciprocal.append(1/ranks[0] if hit else 0)
        print(f"{'HIT' if hit else 'MISS'} | expected page {case['expected_page']} | {case['question']}")
    print(f"Recall@5: {hits/len(cases):.3f}")
    print(f"MRR@5: {sum(reciprocal)/len(reciprocal):.3f}")
    print("Note: page labels are approximate human annotations; review them before treating scores as a benchmark.")
if __name__=="__main__": main()
