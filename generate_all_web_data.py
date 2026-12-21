import os
import subprocess
import json
import pandas as pd
import numpy as np
from MuonTomography.tracking import TrackReconstructor
from MuonTomography.reconstruction import POCAReconstructor, MaterialClassifier

class HiddenObject:
    def __init__(self):
        self.shape_type = 'cylinder'
        self.center = np.array([0.0, 0.0, 0.0])
        self.params = {'radius': 8.6, 'height': 24.4}
class Container:
    def __init__(self):
        self.hidden_object = HiddenObject()

# Added Polymers here!
materials = {
    "G4_Al": "Aluminium", "G4_Fe": "Iron", "G4_Cu": "Copper", "G4_Pb": "Lead", 
    "G4_W": "Tungsten", "G4_U": "Uranium",
    "G4_POLYETHYLENE": "Polyethylene", 
    "G4_POLYSTYRENE": "Polystyrene", 
    "G4_PLEXIGLASS": "Plexiglass",
    "G4_LEXAN": "Polycarbonate"
}

build_dir = os.path.expanduser("~/muon_geant4/build")
macro_path = os.path.join(build_dir, "run.mac")
csv_path = "data/geant4/muon_hits_nt_Hits.csv"

for mat_code, mat_name in materials.items():
    print(f"\n--- Processing {mat_name} ({mat_code}) ---")
    
    with open(macro_path, "w") as f:
        f.write(f"/det/setMaterial {mat_code}\n/run/initialize\n/run/beamOn 5000\nexit\n")
    
    result = subprocess.run(["./muon_sim", "run.mac"], cwd=build_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if result.returncode != 0:
        print(f"ERROR: Geant4 failed for {mat_name}!")
        continue

    try:
        df = pd.read_csv(csv_path, comment='#', names=['event_id', 'plane_id', 'x_mm', 'y_mm', 'z_mm', 'edep_MeV', 'time_ns', 'momentum_MeV'])
    except Exception as e:
        print(f"ERROR reading CSV: {e}")
        continue

    df_clean = df.groupby(['event_id', 'plane_id']).first().reset_index()
    hits_per_event = df_clean.groupby('event_id')['plane_id'].count()
    good_events = hits_per_event[hits_per_event == 8].index
    df_good = df_clean[df_clean['event_id'].isin(good_events)].sort_values(['event_id', 'plane_id']).reset_index(drop=True)
    
    N = len(good_events)
    coords = df_good[['x_mm', 'y_mm', 'z_mm']].values / 10.0
    all_hits = coords.reshape((N, 8, 3))
    
    tracker = TrackReconstructor()
    res = tracker.reconstruct_tracks_vec(all_hits[:, 0:4, :], all_hits[:, 4:8, :])
    res['momenta'] = df_good['momentum_MeV'].values[0::8]
    
    poca = POCAReconstructor()
    poca_pts, mask = poca.reconstruct_density_map(res, angle_threshold_deg=0.5)
    stats = MaterialClassifier().classify(res, Container())

    print(f"  -> Predicted: {stats['predicted_material']} | Angle: {np.mean(res['scattering_angles']):.4f} rad")

    export_dict = {
        "stats": {
            "total_muons": int(df['event_id'].nunique()),
            "reconstructed_muons": int(N),
            "mean_angle": float(np.mean(res['scattering_angles'])),
            "predicted_material": stats['predicted_material'],
            "confidence": float(stats['confidence'] * 100)
        },
        # Exporting the first 8 individual deflection angles (in milliradians for readability)
        "angles": [round(float(a)*1000, 2) for a in res['scattering_angles'][:8]],
        "tracks": [], "hits": [], "poca_points": [], "voxels": []
    }
    
    for i in range(min(200, N)):
        track = []
        for j in range(8):
            track.append({"x": all_hits[i, j, 0], "y": all_hits[i, j, 1], "z": all_hits[i, j, 2]})
            export_dict["hits"].append({"x": all_hits[i, j, 0], "y": all_hits[i, j, 1], "z": all_hits[i, j, 2]})
        export_dict["tracks"].append(track)

    for i in range(min(1000, len(poca_pts))):
        if mask[i]: export_dict["poca_points"].append({"x": poca_pts[i, 0], "y": poca_pts[i, 1], "z": poca_pts[i, 2]})

    grid = poca.density_grid
    half_c = poca.container_size / 2.0
    max_density = np.max(grid)
    if max_density > 0:
        x_idx, y_idx, z_idx = np.where(grid > (max_density * 0.1))
        for xi, yi, zi in zip(x_idx, y_idx, z_idx):
            export_dict["voxels"].append({"x": (xi * poca.voxel_size) - half_c + 0.5, "y": (yi * poca.voxel_size) - half_c + 0.5, "z": (zi * poca.voxel_size) - half_c + 0.5, "density": float(grid[xi, yi, zi] / max_density)})

    with open(f"web/data_{mat_name}.json", 'w') as f:
        json.dump(export_dict, f)

print("\nAll data generated successfully!")
