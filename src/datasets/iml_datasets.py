import json
import os


from .abstract_dataset import AbstractDataset

from tqdm import tqdm
import itertools
import shutil
from pathlib import Path

# Source label of AI images whose generator is unknown (Pixiv AI works).
# -100 is PyTorch's default ignore_index: the source loss and source metrics skip them,
# while detection and localization still use them.
UNKNOWN_SOURCE_LABEL = -100
PIXIV_AI_DIR_NAME = "ai"  # data512/<split>-pixiv/ai/*.png (see data_pipeline/split_pixiv.py)
PIXIV_DIR_SUFFIX = "pixiv"  # matches "pixiv", "train-pixiv", "val-pixiv", "test-pixiv"


def is_unknown_source_ai(img_path):
    """True for a Pixiv AI work, i.e. an image in <...pixiv>/ai/."""
    image_dir = Path(img_path).parent
    return image_dir.name == PIXIV_AI_DIR_NAME and image_dir.parent.name.endswith(PIXIV_DIR_SUFFIX)

# For training: all images, real ones included
class AnimeDataset(AbstractDataset):
    """ a dir contains many json file
        file is organized as:
        [
            {
                "raw": "0000/5468000.jpg",
                "text": "0000/image_info/5468000.txt",
                "mask": "0000/mask/5468000",
                "inpaint": "0000/inpainting/5468000",
                "t2i": "0000/text2image/5468000"
            },
            {
                "raw": "0000/547000.png",
                "text": "0000/image_info/547000.txt",
                "mask": "0000/mask/547000",
                "inpaint": null,
                "t2i": null
            }
        ]
    """

    def _init_dataset_path(self, path):
        self.entry_path = path
        # print(f"got path = {path}")
        try:
            data_descriptions = []
            if os.path.isfile(path):
                initial_data = json.load(open(path, 'r'))
                if isinstance(initial_data, list):
                    data_descriptions.append(initial_data)
                elif isinstance(initial_data, dict):
                    print(f"[Info] Detected index file: {path}")
                    for key, file_path in initial_data.items():
                        if os.path.isfile(file_path):
                            print(f"Loading data from referenced file: {file_path}")
                            loaded_content = json.load(open(file_path, 'r'))
                            if isinstance(loaded_content, list):
                                data_descriptions.append(loaded_content)
                            else:
                                print(f"[Warning] Content of {file_path} is not a list, skipping.")
                        else:
                            print(f"[Warning] Referenced file not found: {file_path}")
                else:
                    # pass
                    raise TypeError(f"Unexpected JSON format in {path}. Expected list or dict.")
            else:
                json_files = os.listdir(path)
                # print(f"json_files = {json_files}")
                for json_file in tqdm(json_files):
                    data_descriptions.append(json.load(open(os.path.join(path, json_file), 'r')))
                print("Loaded all json files")
        except Exception as e:
            raise TypeError(f"Get Error when loading from {path}: {e}")

        tp_list = []
        gt_list = []
        #print("Finish reading json")
        all_records = list(itertools.chain.from_iterable(data_descriptions))
        #print(f"total {len(all_records)} records")

        # iterate over the flattened records with tqdm
        for record in all_records:

            # Add raw image
            if record['raw'] != 'null' and record['raw'] != None:
                raw_img_path = os.path.join(self.raw_img_data_root, record['raw'])
                tp_list.append(raw_img_path)
                gt_list.append('raw')
            else:
                pass
                # print(f"[Exception] {record} raw is None")

            # Add inapinting image
            if record['inpaint'] != 'null' and record['inpaint'] != None:
                inpaint_imgs = [os.path.join(self.edited_img_data_root, img) for img in record["inpaint"]]
                tp_list.extend(inpaint_imgs)
            
                mask_path = [os.path.join(self.edited_img_data_root, record["mask"])] *len(inpaint_imgs)
                gt_list.extend(mask_path)
            # Add t2i image
            if record['t2i'] != 'null' and record['t2i'] != None:
                # t2i_imgs = os.listdir(os.path.join(self.edited_img_data_root, record['t2i']))
                t2i_imgs = [os.path.join(self.edited_img_data_root, img) for img in record["t2i"]]
                # for t2i_img in t2i_imgs:
                    # t2i_img_path = os.path.join(self.edited_img_data_root, record['t2i'], t2i_img)
                tp_list.extend(t2i_imgs)
                gt_list.extend(['text2img']*len(t2i_imgs))
            # else:
                #print(f"[Info] {record} t2i is None")
                # pass
        assert len(tp_list) == len(gt_list), print("{} != {}".format(len(tp_list), len(gt_list)))
        
        return tp_list, gt_list

    # add new
    def __getitem__(self, index, num_trials=3):
        data_dict = super().__getitem__(index)

        img_path = self.tp_path[index]

        # 1: FLUX, 2: SDXL, 3: SD, 0: Real
        # -100: Pixiv AI work, generator unknown (checked first: its path has no generator name)
        if is_unknown_source_ai(img_path):
            source_label = UNKNOWN_SOURCE_LABEL
        elif 'FLUX' in img_path:
            source_label = 1
            # print(f"AnimeDataset: {img_path} -> Label: {source_label}")
        elif any(kw in img_path for kw in ['SDXL', 'Pony', 'Illustrious']):
            source_label = 2
            # print(f"AnimeDataset: {img_path} -> Label: {source_label}")
        elif 'SD' in img_path:
            source_label = 3
            # print(f"AnimeDataset: {img_path} -> Label: {source_label}")
        else:
            source_label = 0
            # print(f"AnimeDataset: {img_path} -> Label: {source_label}")

        import torch
        data_dict['source_label'] = torch.tensor(source_label, dtype=torch.long)

        return data_dict

# For testing: real images excluded, since their pixel F1 is always 0
class AnimeDatasetNoReal(AbstractDataset):
    """ a dir contains many json file
        file is organized as:
        [
            {
                "raw": "0000/5468000.jpg",
                "text": "0000/image_info/5468000.txt",
                "mask": "0000/mask/5468000",
                "inpaint": "0000/inpainting/5468000",
                "t2i": "0000/text2image/5468000"
            },
            {
                "raw": "0000/547000.png",
                "text": "0000/image_info/547000.txt",
                "mask": "0000/mask/547000",
                "inpaint": null,
                "t2i": null
            }
        ]
    """

    def _init_dataset_path(self, path):
        self.entry_path = path
        # print(f"got path = {path}")
        try:
            data_descriptions = []
            if os.path.isfile(path):
                initial_data = json.load(open(path, 'r'))
                if isinstance(initial_data, list):
                    data_descriptions.append(initial_data)
                elif isinstance(initial_data, dict):
                    print(f"[Info] Detected index file: {path}")
                    for key, file_path in initial_data.items():
                        if os.path.isfile(file_path):
                            print(f"Loading data from referenced file: {file_path}")
                            loaded_content = json.load(open(file_path, 'r'))
                            if isinstance(loaded_content, list):
                                data_descriptions.append(loaded_content)
                            else:
                                print(f"[Warning] Content of {file_path} is not a list, skipping.")
                        else:
                            print(f"[Warning] Referenced file not found: {file_path}")
                else:
                    raise TypeError(f"Unexpected JSON format in {path}. Expected list or dict.")
            else:
                json_files = os.listdir(path)
                # print(f"json_files = {json_files}")
                for json_file in tqdm(json_files):
                    data_descriptions.append(json.load(open(os.path.join(path, json_file), 'r')))
                print("Loaded all json files")
        except Exception as e:
            raise TypeError(f"Get Error when loading from {path}: {e}")

        tp_list = []
        gt_list = []
        #print("Finish reading json")
        all_records = list(itertools.chain.from_iterable(data_descriptions))
        #print(f"total {len(all_records)} records")

        # iterate over the flattened records with tqdm
        for record in all_records:

            # skip real images
            # Add raw image
            # if record['raw'] != 'null' and record['raw'] != None:
            #     raw_img_path = os.path.join(self.raw_img_data_root, record['raw'])
            #     tp_list.append(raw_img_path)
            #     gt_list.append('raw')
            # else:
            #     print(f"[Exception] {record} raw is None")

            # Add inapinting image
            if record['inpaint'] != 'null' and record['inpaint'] != None:
                inpaint_imgs = [os.path.join(self.edited_img_data_root, img) for img in record["inpaint"]]
                tp_list.extend(inpaint_imgs)
            
                mask_path = [os.path.join(self.edited_img_data_root, record["mask"])] *len(inpaint_imgs)
                gt_list.extend(mask_path)
            # Add t2i image
            if record['t2i'] != 'null' and record['t2i'] != None:
                # t2i_imgs = os.listdir(os.path.join(self.edited_img_data_root, record['t2i']))
                t2i_imgs = [os.path.join(self.edited_img_data_root, img) for img in record["t2i"]]
                # for t2i_img in t2i_imgs:
                    # t2i_img_path = os.path.join(self.edited_img_data_root, record['t2i'], t2i_img)
                tp_list.extend(t2i_imgs)
                gt_list.extend(['text2img']*len(t2i_imgs))
            # else:
                #print(f"[Info] {record} t2i is None")
                # pass
        assert len(tp_list) == len(gt_list), print("{} != {}".format(len(tp_list), len(gt_list)))
        
        return tp_list, gt_list

    def __getitem__(self, index, num_trials=3):
        data_dict = super().__getitem__(index)

        img_path = self.tp_path[index]
        # print("AnimeDatasetNoReal: " + img_path)

        # 1: FLUX, 2: SDXL, 3: SD, 0: Real
        # -100: Pixiv AI work, generator unknown (checked first: its path has no generator name)
        if is_unknown_source_ai(img_path):
            source_label = UNKNOWN_SOURCE_LABEL
        elif 'FLUX' in img_path:
            source_label = 1
            # print(f"AnimeDatasetNoReal: {img_path} -> Label: {source_label}")
        elif any(kw in img_path for kw in ['SDXL', 'Pony', 'Illustrious']):
            source_label = 2
            # print(f"AnimeDatasetNoReal: {img_path} -> Label: {source_label}")
        elif 'SD' in img_path:
            source_label = 3
            # print(f"AnimeDatasetNoReal: {img_path} -> Label: {source_label}")
        else:
            source_label = 0
            # print(f"AnimeDatasetNoReal: {img_path} -> Label: {source_label}")

        import torch
        data_dict['source_label'] = torch.tensor(source_label, dtype=torch.long)

        return data_dict
