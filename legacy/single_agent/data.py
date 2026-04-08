import xml.etree.ElementTree as ET
import numpy as np


def load_images_names_in_data_set(data_set_name, path_voc):  # 读取文件名
    file_path = path_voc + '/ImageSets/Main/' + data_set_name + '.txt'
    f = open(file_path)
    image_names = f.readlines()  # 读取文件的每一行，一次读取整个文件，跟read()一样，自动将文件内容分析成一个行的列表
    image_names = np.array([x.split() for x in image_names])  # x.split()用来分离字符串，去掉分隔符，然后array创建一维数组
    positive_image_names = []
    for item in image_names:
        if item[1] == '1': #voc数据集中1表示存在目标类别
            positive_image_names.append(item[0])  # append向列表末尾添加元素
    return positive_image_names


def get_bb_of_gt_from_pascal_xml_annotation(xml_name, voc_path):  # 用来读取Annotations目录中的xml文件,得到目标的名字与目标框
    string = voc_path + '/Annotations/' + xml_name + '.xml'
    tree = ET.parse(string)
    root = tree.getroot()
    names = []
    x_min = []
    x_max = []
    y_min = []
    y_max = []
    for child in root:
        if child.tag == 'object':
            for child2 in child:
                if child2.tag == 'name':
                    names.append(child2.text)
                elif child2.tag == 'bndbox':
                    for child3 in child2:
                        if child3.tag == 'xmin':
                            x_min.append(child3.text)
                        elif child3.tag == 'xmax':
                            x_max.append(child3.text)
                        elif child3.tag == 'ymin':
                            y_min.append(child3.text)
                        elif child3.tag == 'ymax':
                            y_max.append(child3.text)
    category_and_bb = np.zeros([np.size(names), 5])
    for i in range(np.size(names)):
        if names[i] == 'aeroplane':
            category_and_bb[i][0] = get_id_of_class_name(names[i])
            category_and_bb[i][1] = x_min[i]
            category_and_bb[i][2] = x_max[i]
            category_and_bb[i][3] = y_min[i]
            category_and_bb[i][4] = y_max[i]
    return category_and_bb


def get_all_annotations(image_names, voc_path):  # 得到所有图片的标注信息
    annotations = []
    for i in range(np.size(image_names)):
        image_name = image_names[0][i]
        annotations.append(get_bb_of_gt_from_pascal_xml_annotation(image_name, voc_path))
    return annotations

def generate_bounding_box_from_annotation(annotation, image_shape):
    length_annotation = annotation.shape[0]  # shape[0]就是读取矩阵第一维度的长度
    masks = np.zeros([image_shape[0], image_shape[1], length_annotation])
    for i in range(0, length_annotation):
        masks[int(annotation[i, 3]):int(annotation[i, 4]), int(annotation[i, 1]):int(annotation[i, 2]), i] = 1
    return masks


def get_id_of_class_name(class_name):
    if class_name == 'pottedplant':
        return 1
    elif class_name == 'bicycle':
        return 2
    elif class_name == 'aeroplane':
        return 3
    elif class_name == 'person':
        return 4
    elif class_name == 'cat':
        return 5
    elif class_name == 'chair':
        return 6
    elif class_name == 'cow':
        return 7
    elif class_name == 'diningtable':
        return 8
    elif class_name == 'dog':
        return 9
    elif class_name == 'horse':
        return 10
    elif class_name == 'pottedplant':
        return 11
    elif class_name == 'sheep':
        return 12
    elif class_name == 'train':
        return 13

