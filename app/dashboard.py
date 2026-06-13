import os
import httpx, pandas as pd, streamlit as st
API=os.getenv("API_BASE_URL","http://localhost:8000")
st.set_page_config(page_title="Prompt Regression Platform",layout="wide")
st.title("LLM Evaluation and Prompt Regression Platform")
runs,prompts,trigger,rollback=st.tabs(["Runs","Prompt versions","Run evaluation","Rollback"])
with runs:
    try:
        data=httpx.get(f"{API}/api/v1/evaluations",timeout=30).json(); rows=[]
        for r in data:
            m=r.get("aggregate_metrics",{}); rows.append({"run_id":r["id"],"status":r["status"],"model":r["model_name"],"faithfulness":m.get("faithfulness"),"answer_relevancy":m.get("answer_relevancy"),"context_precision":m.get("context_precision"),"p95_latency_ms":m.get("p95_latency_ms"),"cost_per_1k":m.get("cost_per_1k_tokens_usd")})
        st.dataframe(pd.DataFrame(rows),use_container_width=True)
    except Exception as exc: st.error(str(exc))
with prompts:
    name=st.text_input("Prompt name",value="support_assistant")
    if st.button("Load versions"):
        try: st.dataframe(pd.DataFrame(httpx.get(f"{API}/api/v1/prompts/{name}/versions",timeout=30).json()),use_container_width=True)
        except Exception as exc: st.error(str(exc))
with trigger:
    p=st.text_input("Evaluation prompt",value="support_assistant"); d=st.text_input("Dataset",value="support_qa_v1")
    if st.button("Run",type="primary"):
        try:
            response=httpx.post(f"{API}/api/v1/evaluations/run",json={"prompt_name":p,"dataset_name":d},timeout=3600); response.raise_for_status(); st.json(response.json())
        except Exception as exc: st.error(str(exc))
with rollback:
    p=st.text_input("Prompt",value="support_assistant",key="rollback_prompt"); v=st.number_input("Target version",1,value=1); reason=st.text_area("Reason",value="Regression detected")
    if st.button("Rollback"):
        try:
            response=httpx.post(f"{API}/api/v1/prompts/{p}/rollback",json={"target_version":int(v),"reason":reason},timeout=30); response.raise_for_status(); st.json(response.json())
        except Exception as exc: st.error(str(exc))
