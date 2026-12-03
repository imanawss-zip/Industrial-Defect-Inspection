
from pathlib import Path
import xml.etree.ElementTree as ET

CLASSES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches"
]

SOURCE = Path("datasets/NEU-DET")
OUTPUT = Path("datasets/NEU-YOLO")


def convert_split(split):
    count_images = 0
    count_boxes = 0

    for class_name in CLASSES:
        image_dir = SOURCE / split / "images" / class_name
        output_images = OUTPUT / "images" / split
        output_labels = OUTPUT / "labels" / split

        output_images.mkdir(parents=True, exist_ok=True)
        output_labels.mkdir(parents=True, exist_ok=True)

        for image_path in sorted(image_dir.glob("*.jpg")):
            xml_path = SOURCE / split / "annotations" / (
                image_path.stem + ".xml"
            )

            if not xml_path.exists():
                raise FileNotFoundError(xml_path)

            root = ET.parse(xml_path).getroot()
            width = int(root.findtext("size/width"))
            height = int(root.findtext("size/height"))

            labels = []

            for obj in root.findall("object"):
                name = obj.findtext("name")

                if name not in CLASSES:
                    raise ValueError(f"Unknown class: {name}")

                box = obj.find("bndbox")
                xmin = float(box.findtext("xmin"))
                ymin = float(box.findtext("ymin"))
                xmax = float(box.findtext("xmax"))
                ymax = float(box.findtext("ymax"))

                if not (0 <= xmin < xmax <= width and
                        0 <= ymin < ymax <= height):
                    raise ValueError(f"Invalid box in {xml_path}")

                x = ((xmin + xmax) / 2) / width
                y = ((ymin + ymax) / 2) / height
                w = (xmax - xmin) / width
                h = (ymax - ymin) / height

                class_id = CLASSES.index(name)
                labels.append(
                    f"{class_id} {x:.6f} {y:.6f} "
                    f"{w:.6f} {h:.6f}"
                )
                count_boxes += 1

            if not labels:
                raise ValueError(f"No objects in {xml_path}")

            destination = output_images / image_path.name

            if destination.exists():
                raise FileExistsError(
                    f"Duplicate image filename: {destination}"
                )

            destination.write_bytes(image_path.read_bytes())

            label_path = output_labels / (image_path.stem + ".txt")
            label_path.write_text(
                "\n".join(labels) + "\n",
                encoding="utf-8"
            )

            count_images += 1

    print(
        f"{split}: {count_images} images, "
        f"{count_boxes} bounding boxes"
    )


def main():
    for split in ("train", "validation"):
        convert_split(split)

    dataset_path = OUTPUT.resolve().as_posix()

    config = (
        f"path: '{dataset_path}'\n"
        "train: images/train\n"
        "val: images/validation\n"
        "names:\n"
    )

    for index, name in enumerate(CLASSES):
        config += f"  {index}: {name}\n"

    (OUTPUT / "data.yaml").write_text(
        config, encoding="utf-8"
    )

    print("YOLO dataset ready:", OUTPUT / "data.yaml")


if __name__ == "__main__":
    main()
