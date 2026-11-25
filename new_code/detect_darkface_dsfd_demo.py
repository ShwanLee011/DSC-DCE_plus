        print("❌ 沒有挑到任何圖片")
        sys.exit(1)

    # ── 找各方法的增強圖資料夾（只需要找一次）────────────────
    method_dirs = {'Input (original)': original_dir}
    for m in base.METHODS:
        enh_dir = base.find_enhanced_dir(darkface_root, m['key'])
        if enh_dir is None or not os.path.exists(enh_dir):
            print(f"⚠️  找不到 {m['name']} 的增強圖資料夾，這張比較圖將略過此欄")
        method_dirs[m['name']] = enh_dir

    # ── 建立偵測器（demo 只跑少數幾張，用完整精度即可）────────
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 使用裝置: {device}")
    detector = base.build_dsfd_detector(device)

    print(f"\n{'='*57}")
    print(f"🎬 開始處理 {len(filenames)} 張樣本；每種方法各自輸出一張圖片")
    print(f"{'='*57}")

    total_saved = 0

    for fname in filenames:
        stem = os.path.splitext(fname)[0]
        print(f"\n📷 {fname}")

        # 每個原始樣本各自一個資料夾，方便在 PPT 中挑選同一場景的不同方法。
        sample_output_dir = os.path.join(output_dir, stem)
        os.makedirs(sample_output_dir, exist_ok=True)

        ref_count = None   # 原圖的偵測數，作為判斷「多/少」的基準

        # 先處理原圖，取得 ref_count，並獨立儲存
        orig_path = find_image_variant(original_dir, stem)
        if orig_path is None:
            print(f"   ❌ 在原圖資料夾找不到 {stem}.*，略過這張")
            continue

        orig_img = cv2.imread(orig_path)
        if orig_img is None:
            print(f"   ❌ 原圖讀取失敗：{orig_path}")
            continue

        orig_faces = base.detect_faces_dsfd(detector, orig_img)
        panel, ref_count = build_comparison_panel(
            "Input (original)", orig_img, orig_faces,
            ref_count=0, panel_height=args.panel_height, is_reference=True)
        out_path = os.path.join(sample_output_dir, "Input_original.jpg")
        if cv2.imwrite(out_path, panel):
            total_saved += 1
            print(f"   💾 Input (original): faces={ref_count} -> {out_path}")
        else:
            print(f"   ⚠️ 原圖輸出失敗：{out_path}")

        enhanced_saved = 0

        # 各增強方法：每個方法獨立輸出，不再橫向拼接
        for m in base.METHODS:
            label = m['name']
            enh_dir = method_dirs.get(label)
            if enh_dir is None:
                continue

            img_path = find_image_variant(enh_dir, stem)
            if img_path is None:
                print(f"   ⚠️  {label}：找不到對應圖片（{stem}.*），略過")
                continue

            img = cv2.imread(img_path)
            if img is None:
                print(f"   ⚠️  {label}：圖片讀取失敗（{img_path}），略過")
                continue

            faces = base.detect_faces_dsfd(detector, img)
            panel, n_faces = build_comparison_panel(
                label, img, faces, ref_count=ref_count,
                panel_height=args.panel_height, is_reference=False)

            # 檔名只含安全字元；例如 DSC-DCE+ (Ours) -> DSC-DCE+_Ours.jpg
            safe_label = "".join(
                ch if ch.isalnum() or ch in "._+-" else "_"
                for ch in label
            ).strip("_")
            out_path = os.path.join(sample_output_dir, f"{safe_label}.jpg")
            if cv2.imwrite(out_path, panel):
                total_saved += 1
                enhanced_saved += 1
                print(f"   💾 {label}: faces={n_faces} -> {out_path}")
            else:
                print(f"   ⚠️ 圖片輸出失敗：{out_path}")

        if enhanced_saved == 0:
            print("   ⚠️ 這個樣本沒有成功輸出任何增強結果；原圖仍已單獨儲存（若寫入成功）")

    print(f"\n{'='*57}")
    print(f"🎉 完成！共儲存 {total_saved} 張獨立圖片，存放於：{output_dir}")
    print("   每個樣本有自己的子資料夾；每個方法是一個獨立 JPG，預設保留原始解析度。")
    print(f"{'='*57}")