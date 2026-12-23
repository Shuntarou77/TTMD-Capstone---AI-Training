
def is_point_inside_polygon(point, polygon):
    """Check whether a point is inside a polygon using ray casting."""

    if len(polygon) < 3:
        return False

    x, y = point
    inside = False
    j = len(polygon) - 1

    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        intersects = (
            (yi > y) != (yj > y)
            and x < (xj - xi) * (y - yi) / (yj - yi) + xi
        )

        if intersects:
            inside = not inside

        j = i

    return inside


def get_vehicle_bottom_center(bbox):
    """Get the bottom-center point of a vehicle bounding box."""

    x1, y1, x2, y2 = bbox

    return (x1 + x2) / 2, y2


def is_vehicle_inside_zone(bbox, polygon):
    """Check whether a vehicle's bottom-center is inside a zone."""

    vehicle_point = get_vehicle_bottom_center(bbox)

    return is_point_inside_polygon(vehicle_point, polygon)


if __name__ == "__main__":
    test_polygon = [
        (100, 100),
        (400, 100),
        (400, 300),
        (100, 300)
    ]

    test_vehicles = {
        "Inside zone": (180, 150, 280, 250),
        "Outside zone": (450, 150, 550, 250),
    }

    print("===== PARKING ZONE UTILITY TEST =====")

    for name, bbox in test_vehicles.items():
        point = get_vehicle_bottom_center(bbox)
        result = is_vehicle_inside_zone(bbox, test_polygon)

        print(f"{name}: {result} | Bottom-center: {point}")
