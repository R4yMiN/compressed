import heapq  # MinHeap
import math
import os
import pickle  # 保存字典
import numpy as np
import sys
import cv2 as cv


# 将灰度值大小排成huffman树，一个灰度值是一个节点
class huffNode:
    def __init__(self, char, freq):
        self.char = char  # 像素值
        self.freq = freq  # 频率值
        self.left = None
        self.right = None
        # 孩子指针

    # 定义小于是为了调用最小堆构建函数时区分大小所准备
    def __lt__(self, other):  # Less Than
        return self.freq < other.freq


class huffCoder:
    def __init__(self):
        self.table = {}

    # 建立树操作
    def build(self, img):
        counts = {}
        for pixel in img.flatten():
            counts[pixel] = counts.get(pixel, 0) + 1  # 取count的第pixel行首列并加一
        heap = [huffNode(p, f) for p, f in counts.items()]
        heapq.heapify(heap)  # 进行最小堆构建,但是现在的数据都不是在叶子节点，只是一个queue

        # 当原来的堆只剩下一个节点，所有的点都到叶子节点了
        while len(heap) > 1:
            # 建立新节点
            node1 = heapq.heappop(heap)
            node2 = heapq.heappop(heap)
            merged = huffNode(None, node1.freq + node2.freq)
            merged.left = node1
            merged.right = node2
            heapq.heappush(heap, merged)

        self.table = {}
        root = heap[0]
        # 进行编码
        self.generate(root, "")
        return self.table

    def generate(self, node, code):
        if node is None: return
        if node.char is not None:
            self.table[node.char] = code  # 为当前节点编码，不管是中间节点还是叶子节点

        self.generate(node.left, code + "0")
        self.generate(node.right, code + "1")

    # 压缩
    def compress(self, file_path, out_huff):
        img_data = np.fromfile(file_path, dtype=np.uint8)
        img = cv.imdecode(img_data, cv.IMREAD_GRAYSCALE)

        if img is None:
            print("读取失败")
            return

        h, w = img.shape
        # 取码表
        code_table = self.build(img)
        # 转成位流，如果整个的文件不满足几倍位数，补齐
        bit_str = "".join([code_table[p] for p in img.flatten()])
        padding = 8 - (len(bit_str) % 8)
        if padding == 8: padding = 0
        bit_str += "0" * padding

        # 打包字节
        byte_arr = bytearray()
        for i in range(0, len(bit_str), 8):
            byte_arr.append(int(bit_str[i:i + 8], 2))

        # 写文件
        with open(out_huff, "wb") as f:
            meta = {'h': h, 'w': w, 'pad': padding, 'table': code_table}
            pickle.dump(meta, f)
            f.write(byte_arr)
        print(f"压缩成功，保存文件为:{out_huff}")

    def decompress(self, huffed, out_bmp):
        with open(huffed, "rb") as f:
            meta = pickle.load(f)
            data = f.read()

        bit_str = "".join([bin(b)[2:].zfill(8) for b in data])  # zfill确保还原的bit是01结构
        if meta['pad'] > 0:
            bit_str = bit_str[:-meta['pad']]

        # 反向查表
        inv_table = {v: k for k, v in meta['table'].items()}
        decoded = []
        curr = ""
        for bit in bit_str:
            curr += bit
            # 取位，如果当前的curr是表中某一节点，执行if
            if curr in inv_table:
                decoded.append(inv_table[curr])
                curr = ""  # 重置

        res = np.array(decoded, dtype=np.uint8).reshape(meta['h'], meta['w'])
        # 支持中文路径保存
        _, img_encode = cv.imencode('.bmp', res)
        img_encode.tofile(out_bmp)

        cv.imshow("decompressed image", res)
        cv.waitKey(0)
        print(f"解压成功，图像保存为：:{out_bmp}")


if __name__ == '__main__':
    app = huffCoder()
    if len(sys.argv) < 3:
        print("用法示例:")
        print("  压缩: python huffman_tool.py -c bridge.bmp")
        print("  解压: python huffman_tool.py -d bridge.huff")
        sys.exit()

    mode = sys.argv[1]
    file_path = sys.argv[2]

    if mode == "-c":
        out_name = file_path.rsplit('.', 1)[0] + ".huff"
        app.compress(file_path, out_name)
    elif mode == "-d":
        out_name = file_path.rsplit('.', 1)[0] + "_restored.bmp"
        app.decompress(file_path, out_name)
        app.decompress(file_path, out_name)