import os
import streamlit as st
from typing import Any, Dict, List, Optional, Tuple
from PIL import Image, ImageDraw
import time
import random
import pandas as pd
from embedding_n_indexing.execute_workflow import process_images
from searching.search_by_text import search_by_text
from searching.search_by_image import search_by_image
from embedding_n_indexing.yolo_detector import extract_bounding_boxes


st.set_page_config(page_title="AI-Driven Image Search", layout="wide")
st.title("🔎 AI-Driven Image Search")
st.caption("Multi-Modal Retrieval Engine (Visual + Semantic)")


# ------------------------
# Utility Functions
# ------------------------
def draw_bbox(image_path: str, bbox: tuple):
    """Draw bounding box on image if bbox is provided."""
    img = Image.open(image_path).convert("RGB")
    if bbox:
        draw = ImageDraw.Draw(img)
        draw.rectangle(bbox, outline="red", width=3)
    return img

def draw_bboxes_pil(image: Image.Image, boxes, labels=None):
    img = image.copy()
    draw = ImageDraw.Draw(img)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        if labels:
            draw.text((x1 + 4, y1 + 4), labels[i], fill="white", stroke_width=2, stroke_fill="black")
    return img
# ------------------------
# Tabs
# ------------------------
tab1, tab2, tab3 = st.tabs(["📷 Search by Image", "✍️ Search by Text", "⚙️ Image Embedding & Indexing"])


# ------------------------
# TAB 1: Search by Image
# ------------------------
with tab1:
    st.subheader("📷 Search by Image")
    
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    toggle = st.radio("Search Mode", ["Whole Scene", "Objects Only"], horizontal=True)

    if uploaded_file:
        with st.spinner("Uploading..."):
            query_img = Image.open(uploaded_file).convert("RGB")
            st.image(query_img, caption="Query Image", width=250)

        # Run detection & show object picker when "Objects Only" is selected
        if toggle == "Objects Only":
            # Detect once per image; store in session
            if "detected_key" not in st.session_state or st.session_state.detected_key != uploaded_file.name:
                with st.spinner("Detecting objects..."):
                    crops, boxes, names, confs, bbox_rel, (W, H) = extract_bounding_boxes(query_img, conf=0.25, iou=0.45)
                st.session_state.detected_key = uploaded_file.name
                st.session_state.obj_crops   = crops
                st.session_state.obj_boxes   = boxes
                st.session_state.obj_names   = names
                st.session_state.obj_confs   = confs
                st.session_state.obj_pick    = None  # reset selection

            crops   = st.session_state.get("obj_crops", [])
            boxes   = st.session_state.get("obj_boxes", [])
            names   = st.session_state.get("obj_names", [])
            confs   = st.session_state.get("obj_confs", [])

            if not crops:
                st.warning("No objects were detected. Use whole scene.")
            else:
                st.caption("Detected objects (click **Select** under one item):")

                # Optional context view with boxes on the original
                try:
                    st.image(draw_bboxes_pil(query_img, boxes, [f"{n} {c:.2f}" for n, c in zip(names, confs)]),
                             caption="Detections", width='stretch')
                except Exception:
                    pass

                cols = st.columns(4)
                for i, crop in enumerate(crops):
                    with cols[i % 4]:
                        st.image(crop, caption=f"#{i+1} {names[i]} ({confs[i]:.2f})")
                        if st.button("Select", key=f"pick_{i}"):
                            st.session_state.obj_pick = i

                pick = st.session_state.get("obj_pick")
                if pick is not None:
                    st.success(f"Selected: #{pick+1} {names[pick]} ({confs[pick]:.2f})")

        # Search button: Whole vs Objects Only
        if st.button("🔍 Search (by Image)"):
            st.info(f"Running {toggle} search...")
            with st.spinner("Searching..."):
                status = st.status("Starting…", expanded=True)
                progress = st.progress(0)
                log_area = st.empty()
                logs = []

                def ui_report(step=None, total=None, message="", done=False):
                    if done:
                        status.update(label="Completed", state="complete", expanded=False)
                        progress.progress(100)
                        return
                    if step and total:
                        pct = int(step / total * 100)
                        progress.progress(pct)
                        status.update(label=message, state="running", expanded=True)
                    logs.append(f"➡️ {message}")
                    log_area.write("\n".join(logs[-10:]))

                # Decide which image to search with
                if toggle == "Objects Only":
                    pick = st.session_state.get("obj_pick")
                    if pick is None:
                        st.warning("Please select an object above before searching.")
                        st.stop()
                    object_img = st.session_state.obj_crops[pick]
                    final_rows = search_by_image(object_img, report=ui_report)
                else:
                    final_rows = search_by_image(query_img, report=ui_report)

            # Display results (existing code)
            if not final_rows:
                st.warning("No results found.")
            else:
                st.success(f"Found {len(final_rows)} results")
                cols = st.columns(3)
                for i, r in enumerate(final_rows):
                    with cols[i % 3]:
                        if r.get("image_path") and os.path.exists(r["image_path"]):
                            if r.get("kind") == "localized" and r.get("bbox"):
                                img = draw_bbox(r["image_path"], r["bbox"])
                                st.image(img, caption=f"Rank {r['fused_rank']} | Score {r['fused_score']:.2f} | Path {r['image_path']}")
                            else:
                                st.image(r["image_path"], caption=f"Rank {r['fused_rank']} | Score {r['fused_score']:.2f} | Path {r['image_path']}")
                        else:
                            st.error(f"⚠️ Image not found: {r.get('image_path', 'Path missing')}")
                            st.write(f"**Rank:** {r['fused_rank']} | **Score:** {r['fused_score']:.2f}")
                        with st.expander("Why it matched?"):
                            st.json(r.get("why_matched", {}))
        # if st.button("🔍 Search (by Image)"):
        #     st.info(f"Running {toggle} search...")
        #     with st.spinner("Searching..."):
        #         status = st.status("Starting…", expanded=True)   # shows a live status box
        #         progress = st.progress(0)                        # progress bar
        #         log_area = st.empty()                            # optional: running log
        #         logs = []
        #         def ui_report(step=None, total=None, message="", done=False):
        #             if done:
        #                 status.update(label="Completed", state="complete", expanded=False)
        #                 progress.progress(100)
        #                 return
        #             if step and total:
        #                 pct = int(step / total * 100)
        #                 progress.progress(pct)
        #                 status.update(label=message, state="running", expanded=True)
        #             # keep a small rolling log
        #             logs.append(f"➡️ {message}")
        #             log_area.write("\n".join(logs[-10:]))

        #         final_rows = search_by_image(query_img, report=ui_report)
        #     # Display results
        #     if not final_rows:
        #         st.warning("No results found.")
        #     else:
        #         st.success(f"Found {len(final_rows)} results")

        #         cols = st.columns(3)
        #         for i, r in enumerate(final_rows):
        #             with cols[i % 3]:
        #                 # Check if image_path exists and is valid
        #                 if r.get("image_path") and os.path.exists(r["image_path"]):
        #                     if r.get("kind") == "localized" and r.get("bbox"):
        #                         img = draw_bbox(r["image_path"], r["bbox"])
        #                         st.image(img, caption=f"Rank {r['fused_rank']} | Score {r['fused_score']:.2f} | Path {r['image_path']}")
        #                     else:
        #                         st.image(r["image_path"], caption=f"Rank {r['fused_rank']} | Score {r['fused_score']:.2f} | Path {r['image_path']}")
        #                 else:
        #                     # Display placeholder when image path is missing or invalid
        #                     st.error(f"⚠️ Image not found: {r.get('image_path', 'Path missing')}")
        #                     st.write(f"**Rank:** {r['fused_rank']} | **Score:** {r['fused_score']:.2f}")

        #                 with st.expander("Why it matched?"):
        #                     st.json(r.get("why_matched", {}))


# ------------------------
# TAB 2: Search by Text
# ------------------------
with tab2:
    st.subheader("✍️ Search by Text")
    query = st.text_input("Enter your search query")

    if query:
        if st.button("🔍 Search (by Text)"):
            with st.spinner("Searching..."):
                # try:
                status = st.status("Starting…", expanded=True)   # shows a live status box
                progress = st.progress(0)                        # progress bar
                log_area = st.empty()                            # optional: running log
                logs = []
                def ui_report(step=None, total=None, message="", done=False):
                    if done:
                        status.update(label="Completed", state="complete", expanded=False)
                        progress.progress(100)
                        return
                    if step and total:
                        pct = int(step / total * 100)
                        progress.progress(pct)
                        status.update(label=message, state="running", expanded=True)
                    # keep a small rolling log
                    logs.append(f"➡️ {message}")
                    log_area.write("\n".join(logs[-10:]))

                final_rows, rewrites = search_by_text(query, top_k=12, report=ui_report)
                # except Exception as e:
                #     st.error(f"Error during search: {e}")
                #     final_rows, rewrites = [], []

            # Show rewrites to user
            if rewrites:
                st.caption("💡 Did you mean:")
                for rw in rewrites:
                    st.code(rewrites[rw], language="markdown")

            # Display results
            if not final_rows:
                st.warning("No results found.")
            else:
                st.success(f"Found {len(final_rows)} results")

                cols = st.columns(3)
                for i, r in enumerate(final_rows):
                    with cols[i % 3]:
                        # Check if image_path exists and is valid
                        if r.get("image_path") and os.path.exists(r["image_path"]):
                            if r.get("kind") == "localized" and r.get("bbox"):
                                img = draw_bbox(r["image_path"], r["bbox"])
                                st.image(img, caption=f"Rank {r['fused_rank']} | Score {r['fused_score']:.2f} | Path {r['image_path']}")
                            else:
                                st.image(r["image_path"], caption=f"Rank {r['fused_rank']} | Score {r['fused_score']:.2f} | Path {r['image_path']}")
                        else:
                            # Display placeholder when image path is missing or invalid
                            st.error(f"⚠️ Image not found: {r.get('image_path', 'Path missing')}")
                            st.write(f"**Rank:** {r['fused_rank']} | **Score:** {r['fused_score']:.2f}")

                        with st.expander("Why it matched?"):
                            st.json(r.get("why_matched", {}))

# ------------------------
# TAB 3: Image Embedding & Indexing
# ------------------------
with tab3:
    st.subheader("⚙️ Image Embedding & Indexing")

    folder_path = st.text_input("Enter folder path containing images:")
    st.caption("💡 Press **Enter** after typing the folder path to detect images")

    if folder_path and os.path.isdir(folder_path):
        image_files = [f for f in os.listdir(folder_path)
                       if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))]

        if len(image_files) == 0:
            st.warning("No image files found in this folder.")
        else:
            st.info(f"Found {len(image_files)} images in folder.")

            if st.button("🚀 Start Indexing"):
                # Setup status table
                file_status = pd.DataFrame([{
                    "File": f,
                    "Status": "Pending"
                } for f in image_files])

                progress_bar = st.progress(0)
                status_table = st.empty()

                # Run workflow (consume generator)
                for fp, status, progress in process_images(folder_path):
                    fname = os.path.basename(fp)
                    file_status.loc[file_status["File"] == fname, "Status"] = status
                    progress_bar.progress(progress)
                    status_table.table(file_status)

                st.success("✅ All images indexed successfully!")

    elif folder_path:
        st.error("⚠️ Invalid folder path. Please check again.")
