from fastapi import FastAPI

app = FastAPI(
    title="AEGIS-Net Backend",
    version="0.1.0",
    description="Autonomous Emergency Grid & Intelligent Simulation Network (Wildfire Management Focus)",
)


@app.get("/health", tags=["system"])
async def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "aegis-net-backend"}
