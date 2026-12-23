
import json
from pathlib import Path

CONFIG_PATH = Path("config/parking_zones.json")

VALID_CLASSES = {"Car", "Motorcycle", "Van", "Other"}


def validate_config():
    print("===== PARKING CONFIGURATION VALIDATOR =====")

    if not CONFIG_PATH.exists():
        print("[ERROR] Configuration file not found:", CONFIG_PATH)
        return

    try:
        with CONFIG_PATH.open("r", encoding="utf-8-sig") as file:
            config = json.load(file)
    except json.JSONDecodeError as error:
        print("[ERROR] Invalid JSON:", error)
        return

    if not isinstance(config, dict):
        print("[ERROR] The configuration must be a JSON object.")
        return

    cameras = config.get("cameras")

    if not isinstance(cameras, list):
        print("[ERROR] 'cameras' must be a list.")
        return

    camera_ids = set()
    errors = []

    for camera_index, camera in enumerate(cameras):
        location = f"Camera #{camera_index + 1}"

        if not isinstance(camera, dict):
            errors.append(f"{location} must be an object.")
            continue

        camera_id = camera.get("camera_id")

        if not isinstance(camera_id, str) or not camera_id.strip():
            errors.append(f"{location} has a missing or invalid camera_id.")
        elif camera_id in camera_ids:
            errors.append(f"Duplicate camera_id: {camera_id}")
        else:
            camera_ids.add(camera_id)

        if not isinstance(camera.get("camera_name"), str):
            errors.append(f"{location} has a missing or invalid camera_name.")

        zones = camera.get("zones")

        if not isinstance(zones, list):
            errors.append(f"{location}: 'zones' must be a list.")
            continue

        zone_ids = set()

        for zone_index, zone in enumerate(zones):
            zone_location = f"{location}, Zone #{zone_index + 1}"

            if not isinstance(zone, dict):
                errors.append(f"{zone_location} must be an object.")
                continue

            zone_id = zone.get("zone_id")

            if not isinstance(zone_id, str) or not zone_id.strip():
                errors.append(f"{zone_location} has a missing or invalid zone_id.")
            elif zone_id in zone_ids:
                errors.append(f"{location} has duplicate zone_id: {zone_id}")
            else:
                zone_ids.add(zone_id)

            if not isinstance(zone.get("zone_name"), str):
                errors.append(f"{zone_location} has a missing or invalid zone_name.")

            if zone.get("zone_type") not in {"no_parking", "parking_allowed"}:
                errors.append(f"{zone_location} has an invalid zone_type.")

            allowed_classes = zone.get("allowed_classes")

            if not isinstance(allowed_classes, list):
                errors.append(f"{zone_location}: allowed_classes must be a list.")
            elif any(vehicle not in VALID_CLASSES for vehicle in allowed_classes):
                errors.append(f"{zone_location} contains an unknown vehicle class.")

            polygon = zone.get("polygon")

            if not isinstance(polygon, list):
                errors.append(f"{zone_location}: polygon must be a list.")

            duration = zone.get("max_parking_duration_seconds")

            if duration is not None:
                if not isinstance(duration, (int, float)) or isinstance(duration, bool) or duration < 0:
                    errors.append(f"{zone_location} has an invalid parking duration.")

    if errors:
        print("\n[FAILED] Configuration contains errors:")
        for error in errors:
            print("-", error)
        return

    print("\n[SUCCESS] Configuration structure is valid.")
    print("Cameras configured:", len(cameras))

    if not cameras:
        print("[INFO] No cameras configured yet.")
    else:
        for camera in cameras:
            print(f"- {camera['camera_id']}: {camera['camera_name']}")
            print("  Zones:", len(camera["zones"]))


if __name__ == "__main__":
    validate_config()
