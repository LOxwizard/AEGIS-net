# AEGIS-Net Backend

Python 3.10+ backend for **AEGIS-Net** featuring FastAPI, `asyncio`, Celery + Redis (with local eager fallback), multi-modal wildfire telemetry ingestion (NASA FIRMS, NOAA, Sentinel-2 SWIR, FLAME UAV), Simulator Agent (Rothermel ROS, U-Net, YOLOv8, ΔT feedback loop), Planner Agent (local FAISS RAG over FEMA/NWCG SOPs), Incident Commander approval workflow, Broadcaster Agent (Civil Sirens, WEA, EAS, Tactical JSON + retry buffer), and Responder Agent (A* / Dijkstra dynamic pathfinding).

*(Stage 0 repository skeleton — engineering instructions and Knowledge Base live externally in `AI-WorkOS/`.)*
