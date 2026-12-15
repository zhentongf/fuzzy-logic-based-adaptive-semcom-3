"""运行包头路网仿真，每秒导出在途车辆的平面坐标（米）。"""

import csv
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "sumo-files" / "map_baotou.sumocfg"
OUTPUT = ROOT / "data" / "sim_car_coordinates_from_sumo_baotou.csv"


def main():
    sumo = shutil.which("sumo")
    if not sumo and "SUMO_HOME" in os.environ:
        sumo = shutil.which("sumo", path=str(Path(os.environ["SUMO_HOME"]) / "bin"))
    if not sumo:
        raise SystemExit("找不到 sumo，请配置 PATH 或 SUMO_HOME。")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as folder:
        fcd = Path(folder) / "positions.xml"
        result = Path(folder) / OUTPUT.name
        subprocess.run(
            [sumo, "-c", str(CONFIG), "--step-length", "1",
             "--fcd-output", str(fcd), "--no-step-log", "true"],
            check=True,
        )

        count = 0
        with result.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time_s", "flow_id", "vehicle_id", "x_m", "y_m"])
            for _, step in ET.iterparse(fcd):
                if step.tag != "timestep":
                    continue
                second = int(float(step.attrib["time"]))
                for vehicle in step.iterfind("vehicle"):
                    attrs = vehicle.attrib
                    vehicle_id = attrs["id"]
                    flow_id = vehicle_id.rsplit(".", 1)[0]
                    writer.writerow([second, flow_id, vehicle_id, attrs["x"], attrs["y"]])
                    count += 1
                step.clear()

        # 仿真和转换均成功后再替换旧文件。
        result.replace(OUTPUT)
    print(f"{OUTPUT} ({count} rows)")


if __name__ == "__main__":
    main()
