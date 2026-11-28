# one-off script to extract just test samples from zipped dataset

import argparse
import zipfile
from pathlib import Path

TEST_LIST_FILES = [
    "list/list/test.txt",
    "list/list/test_split/test8_night.txt",
    "list/list/test_split/test2_hlight.txt",
]

MASK_PREFIXES = [
    "laneseg_label_w16_test/laneseg_label_w16_test/",
    "laneseg_label_w16/laneseg_label_w16/"
]

def extract_test_splits(zip_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        archive_members = set(zf.namelist())
        to_extract = set()
        image_relative_paths = set()

        # read test list files from the archive
        for list_file in TEST_LIST_FILES:
            if list_file not in archive_members:
                print(f"> [ERROR] list file {list_file} not in zip archive")
                continue

            to_extract.add(list_file)
            lines = zf.read(list_file).decode("utf-8").splitlines()
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                relative_path = line.split()[0].lstrip("/")
                image_relative_paths.add(relative_path)

        # get corresponding images and gt masks
        missing_images = 0
        missing_masks = 0

        for image_path in image_relative_paths:
            if image_path in archive_members:
                to_extract.add(image_path)
            else:
                missing_images += 1

            # try to get corresponding mask file
            mask_path = image_path.replace(".jpg", ".png")
            found_mask = False
            for prefix in MASK_PREFIXES:
                path = prefix + mask_path
                if path in archive_members:
                    to_extract.add(path)
                    found_mask = True
                    break
            if not found_mask:
                missing_masks += 1

        # extract files
        print(f"> FOund {len(image_relative_paths)} test images across {len(TEST_LIST_FILES)} splits")
        print(f"> Extracting {len(to_extract)} files to {output_dir}...")

        for i, member in enumerate(sorted(to_extract), start=1):
            zf.extract(member, path=output_dir)
            if i % 500 == 0 or i == len(to_extract):
                print(f">   extracted {i}/{len(to_extract)} files")

        print(f"> Extraction complete.\n  {missing_images} missing images, {missing_masks} missing masks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract only test splits of CULane 10k subset")
    parser.add_argument("--zip_path", type=Path, default=Path("data/culane_subset_10k.zip"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/culane_subset"))
    args = parser.parse_args()

    extract_test_splits(args.zip_path, args.output_dir)