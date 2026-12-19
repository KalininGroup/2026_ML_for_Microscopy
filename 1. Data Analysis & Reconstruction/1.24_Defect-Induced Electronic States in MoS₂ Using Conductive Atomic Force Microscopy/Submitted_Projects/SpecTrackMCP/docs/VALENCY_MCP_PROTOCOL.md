# Valency MCP Integration Protocol — SpectroTrack-MCP

## 1. Role of Valency MCP in the Scientific Loop
Valency MCP (`https://labs.valency.io/mcp`) is integrated as a **load-bearing scientific reasoning module** (Cycle 7) rather than a cosmetic chat wrapper. It solves two core bottlenecks of Challenge 1.24:
1. **Material-Agnostic Generalizability (Goal 6):** Instead of hardcoding MoS₂ bandgaps or defect energy tables, the pipeline queries Valency MCP dynamically for any target 2D semiconductor (`MoS2`, `WSe2`, `WS2`, `hBN`, etc.).
2. **Physical Defect Identification & Artifact Auditing (Goals 4 & 5):** Unsupervised ML clustering groups defects by morphology + spectroscopy, while Valency MCP grounds each cluster in peer-reviewed cAFM, STM/STS, and DFT literature with verified citations and explicit tip-induced band bending (TIBB) caveats.

---

## 2. MCP Connection & Authentication

### Remote Endpoint
```text
https://labs.valency.io/mcp
```

### Supported Connection Modes in `src/spectrotrack/valency_agent.py`
1. **Live Streamable HTTP MCP Client (`mcp` Python SDK):**
   - Connects directly to `https://labs.valency.io/mcp` using Streamable HTTP transport with OAuth bearer token (via `VALENCY_MCP_TOKEN` environment variable or interactive OAuth session).
   - Discovers available server tools dynamically (`list_tools()`) and invokes:
     - `semantic_search_papers`
     - `search_by_abstract` / `search_by_title`
     - `get_paper_by_id`
     - `find_similar_papers`
     - `get_citing_papers`
2. **External MCP Host Bridge (Claude Code / Gemini CLI / Antigravity):**
   - Exports exact structured query manifests (`outputs/valency_query_manifest.json`) so any authenticated MCP host can execute the exact queries and feed responses back into `valency_agent.py --ingest-responses`.
3. **Deterministic Audit Cache (`outputs/valency_audit_trail.json`):**
   - Every live Valency MCP tool call (timestamp, tool name, arguments, raw returned paper IDs, titles, DOIs/arXiv IDs, abstracts, and scoring weights) is logged verbatim to JSON so judges can verify provenance and reproduce the exact attribution report offline.

---

## 3. Three-Stage Literature Query Pipeline

### Stage 7A: Material Priors (`fetch_material_priors`)
- **Inputs:** `material_name` (e.g., `"MoS2"`), `technique="conductive AFM"`.
- **Queries:**
  1. `"{material} monolayer multilayer bandgap conductive AFM scanning tunneling spectroscopy"`
  2. `"{material} point defects sulfur vacancy antisite impurity mid-gap states STS DFT"`
- **Extracted Structured Priors:** Published bandgap range (eV), typical cAFM apparent gap & lever-arm factor $\alpha$, and candidate defect taxonomy (e.g., $V_S$, $O_S$, $V_{\text{Mo}}$, substitutional dopants, carbon/hydrocarbon adsorbates).

### Stage 7B: Observable-Driven Defect Attribution (`attribute_defect_class`)
- **Inputs:** Extracted multimodal defect descriptor dictionary from Cycles 4–6:
  - Apparent height $\Delta z$ (pm) & polarity (`protrusion` / `depression` / `flat`)
  - Lateral topographic radius $r_{\text{topo}}$ (nm) and electronic halo radius $r_{\text{elec}}$ (nm)
  - Detected mid-gap peak voltages $\{V_{\text{mg}}\}$ (V) and normalized position within empirical gap $(V_{\text{mg}} - V_{\text{VBM}})/(V_{\text{CBM}} - V_{\text{VBM}}) \in [0, 1]$
  - Rectification ratio and forward/reverse sweep hysteresis $\Delta V_{\text{hyst}}$ (V)
- **Queries:**
  - Automatically formats targeted queries combining material + polarity + relative mid-gap energy + hysteresis/charge-trapping behavior.
  - Expands top papers via `find_similar_papers` to check experimental + DFT consensus.
- **Scoring Rubric (Transparent & Auditable):**
  Each candidate defect identity receives a composite evidence score in $[0, 1]$ across 5 physical dimensions:
  1. Mid-gap energy alignment (accounting for TIBB lever-arm $\alpha \in [0.3, 0.8]$)
  2. Topographic polarity & height consistency
  3. Lateral spatial extent / charge-halo consistency
  4. Transport polarity / rectification & hysteresis match
  5. Independent literature consensus count (number of corroborating peer-reviewed / arXiv papers)

### Stage 7C: cAFM Physics & Artifact Self-Audit (`audit_cafm_artifacts`)
- **Queries:**
  - `"{material} tip-induced band bending TIBB lever arm conductive AFM STS"`
  - `"conductive AFM 2D semiconductor hysteresis charge trapping water meniscus artifact"`
- **Output:** Explicit scientific caution notes attached to every defect card (distinguishing intrinsic electronic defect states from TIBB energy scaling, Schottky barrier inhomogeneity, or ambient/tip-state artifacts).
