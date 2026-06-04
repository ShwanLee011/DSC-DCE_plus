import os
import hashlib

def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def build_hash_dict(folder):
    hash_dict = {}
    for fname in sorted(os.listdir(folder)):
        path = os.path.join(folder, fname)
        if os.path.isfile(path):
            hash_dict[fname] = md5(path)
    return hash_dict

lolv2_dir = "D:\My_Master_Project\LOLv2\Real_captured\Test\Low"
velol_dir = "D:\My_Master_Project\VE-LOL-L\VE-LOL-L-Cap-Full\VE-LOL-L-Cap-Low_test"

lolv2_hash = build_hash_dict(lolv2_dir)
velol_hash = build_hash_dict(velol_dir)

# 比對
same = True
for k in lolv2_hash:
    if k not in velol_hash:
        print("missing:", k)
        same = False
        continue
    if lolv2_hash[k] != velol_hash[k]:
        print("different:", k)
        same = False

print("ALL SAME:", same)