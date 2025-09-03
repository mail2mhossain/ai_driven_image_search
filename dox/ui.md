
### 📝 Description for Image Embedding & Indexing Tab

The **Image Embedding & Indexing** tab prepares your images for search. Each image must be processed (embedded and indexed) so the system can understand both its **visual content** and **semantic meaning**.

#### 🔧 How to Use

1. **Enter a folder path**

   * Type or paste the full path to the folder where your images are stored.
   * **Press `Enter` after typing the path** to confirm.
   * Example:

     * Windows → `C:/Users/YourName/Pictures/MyImages`
     * Linux/Mac → `/home/yourname/images`

2. **Check for detected images**

   * After pressing `Enter`, the app will automatically scan the folder.
   * It shows how many image files were found (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`).

3. **Start the indexing process**

   * Click **🚀 Start Indexing** to begin embedding and indexing.
   * Each image will be processed in the background:

     * **Embeddings** are created using AI models (visual + text).
     * **Objects inside images** are detected and embedded individually.
     * **Metadata** (hash, perceptual hash, model version, etc.) is recorded.

4. **Track progress**

   * A progress bar shows overall completion.
   * A live status table displays each image status:

     * **Pending** → waiting
     * **Indexing...** → currently processing
     * **Indexed ✅** → successfully processed
     * **Error** → failed (with error message)

5. **Completion**

   * Once all images are indexed, they are ready for searching in the *Search by Image* and *Search by Text* tabs.

#### 💡 Tips

* Always press **Enter** after typing a folder path.
* Ensure the folder path is correct and accessible.
* Re-run indexing if new images are added later.
* Large folders with high-resolution images may take longer.

---



### 📝 Description for *Search by Text* Tab

The **Search by Text** tab allows you to find images using plain language queries. The system converts your words into **semantic embeddings** and matches them against both **captions** and **object-level details** of the indexed images.

#### 🔧 How to Use

1. **Enter your query**

   * Type any natural language description into the text box.
   * Examples:

     * `"a red sports car on the street"`
     * `"person holding a yellow umbrella"`
     * `"dog running in the park at night"`

2. **Start the search**

   * Click **🔍 Search (by Text)**.
   * The system will:

     * Normalize your query (clean formatting).
     * Generate a few **rewrites** (variations) to broaden search coverage.
     * Search across all variants in the database.
     * Fuse results using **Reciprocal Rank Fusion (RRF)** for best ranking.

3. **Review query rewrites**

   * A **“Did you mean”** section shows alternate phrasings your query was expanded into.
   * These are automatically searched behind the scenes; you don’t need to re-enter them.
   * Example:

     ```
     Did you mean:
     photo of a red car
     red car photo
     ```

4. **View results**

   * Images are displayed in a grid (3 per row).
   * Each image shows its **rank** and **fused score** (confidence of match).
   * If a specific object inside an image was matched, a **red bounding box** highlights it.

5. **Understand why it matched**

   * Each result includes an expandable section (**“Why it matched?”**) with details such as:

     * Matching signals (e.g., *text → embedding similarity*).
     * Notes explaining ranking decisions (e.g., *localized object detected*).

#### 💡 Tips

* Use descriptive queries for best results.
* The system understands **objects**, **attributes**, and **scenes** (e.g., *“blue car door”* or *“sunset beach”*).
* Broader queries (e.g., *“cat”*) return more results; specific ones (e.g., *“black cat on sofa”*) narrow it down.

---

