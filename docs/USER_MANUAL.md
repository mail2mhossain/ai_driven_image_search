# Smriti user manual

Smriti (স্মৃতি) finds pictures by what they show. A search is a few words, in English or in Bengali, or another picture. The models that do the work run on this PC, so pictures and searches stay on it.

The app opens in Bengali. **বাংলা | English**, at the top right of the window, switches the screens and this manual to English and back; the choice is remembered.

This manual is also inside the app: press **F1** on any screen, or choose **Help** at the top.

## Quick start

1. Start Smriti. The first time, it opens on a welcome screen that offers to download its models. Press **Download the models**. This needs the internet once.
2. Press **Add a folder**, on the welcome screen while the download runs or on the **Folders** screen at any time. Choose a folder of pictures. Smriti starts scanning it at once.
3. Open **Search**. Type what a picture shows, for example *a boat on a river at sunset* or *নদীর ধারে নৌকা*, and press **Search**.

Search works as soon as the first pictures are scanned. The rest of the folder is added while the scan goes on.

## What Smriti needs

- Windows 10 (version 1903 or later) or Windows 11, 64-bit.
- For the **Standard** models: a graphics card with 3 GB of memory or more, and 12 GB of memory in the PC. The download is 4.9 GB.
- For the **Light** models: any 64-bit processor and 8 GB of memory. The download is 3.1 GB. Scanning is slow without a graphics card, and Bengali searches are weaker.
- Disk space for the models and for an index of each folder.
- The internet for the model download only. After that Smriti works offline.

Smriti reads JPEG, PNG, BMP, WebP and HEIC pictures. Camera RAW files and videos are counted during a scan and left out.

**HEIC pictures** (from iPhones) need two free add-ons from the Microsoft Store: *HEIF Image Extensions* and *HEVC Video Extensions*. Without them Smriti lists the HEIC files as unreadable and says so on the Folders screen.

## The first start

The first time Smriti starts, it opens on a welcome screen. It shows the set of models suggested for the PC, Standard or Light, and a button, **Download the models**, with the size of the download. The download can be stopped and continued later; it carries on from where it was.

Once the download has started, the same screen offers **Add a folder**, so a folder can be chosen without waiting. Smriti lists that folder's pictures at once. When the models have arrived it scans the folder again by itself, and that prepares the pictures for search.

**Later** closes the welcome screen without downloading. Until the models are on the PC, the Search and Folders screens show **Search needs its models** with the same download button. The welcome screen is shown only while no folder is added and the models are missing.

Smriti suggests a set of models for the PC, Standard or Light. To change it, open **Settings**, then **Models**. A folder is indexed with one set. After a change, the next scan of a folder prepares its pictures for search by text again. The objects found and the descriptions are kept.

## Folders

Each folder added to Smriti gets its own index. The pictures stay where they are and are never changed. Subfolders are included.

### Adding and scanning

Press **Add a folder** and choose the folder. The scan has six steps. The folder's card names the one it is in:

1. **Looking for pictures.** Every picture is listed and a small copy is made for the screen.
2. **Preparing pictures for search by text.** After this step a picture can be found by words.
3. **Finding the objects in each picture.** After this step search by image can find one object.
4. **Sorting pictures into photos, screenshots, documents and graphics.** This takes a moment.
5. **Describing each picture and reading the text in it.** A short description is written, and printed words are read. This is the slowest step. Search already works while it runs.
6. **Grouping pictures into events and similar shots.** Pictures taken close together in time are put into events, and those taken moments apart that look alike into sets of similar shots.

A scan can be paused with **Pause**, or ended with **Stop**. Nothing is lost: the next scan continues from where the last one ended. Closing Smriti during a scan is also safe.

A folder of 50,000 pictures takes hours to scan fully on a PC with a graphics card, and much longer without one. Search by text is ready long before the descriptions are.

### The buttons on a folder

- **Open** shows the folder in the Gallery.
- **Scan now** looks for new, changed, moved and deleted pictures and finishes any step that is not complete.
- **Relocate…** tells Smriti where a folder is after it was moved or its drive letter changed. The index is kept.
- **Describe again…** throws away the folder's descriptions and writes them again.
- **Remove…** deletes the folder's index. The pictures are not touched.

### Keeping the indexes up to date

With **Keep the indexes up to date** switched on, Smriti watches the folders while it is open. A few seconds after pictures are added, changed, moved or deleted, it scans that folder again. These scans use the models on this PC only.

Each time Smriti opens, it also checks every folder once, one after another, for pictures added, changed, moved or deleted while it was closed. A folder with nothing new is done in a moment; new pictures are indexed straight away. The same check runs when the setting is switched on.

While any scan runs, the top of the window shows the folder's name and a progress bar, on every screen. The bar shows the step the scan is in, so it fills more than once in a long scan. A click on it opens the Folders screen, which has the details.

With the setting switched off, nothing is checked by itself: changes are found when **Scan now** is pressed.

### A folder that is not there

When a folder is on a drive that is unplugged, its card says **This folder is not there right now**. Its index is kept. Reconnect the drive, or use **Relocate…** if the folder has moved.

### Where the indexes are kept

The indexes are not stored in the folders of pictures. They are kept together in one folder of Smriti's own, on the drive Windows is on. They take about 5 to 6 GB for 50,000 pictures.

At the bottom of the Folders screen, **Where the indexes are kept** shows that folder and the size of all indexes together.

- **Change…** chooses another folder, for example on a larger drive. Smriti makes a folder named `Smriti indexes` inside it and moves every index there. The screen first shows how much there is to move and how much space is free.
- **Use the default folder** moves them back to Smriti's own folder.
- Search and scans wait while the indexes are moved. If the move fails or is cancelled, the indexes stay where they were.
- A network drive is refused: an index there is slow and can be damaged. A removable drive is allowed, but while it is not connected the folders cannot be searched or scanned.
- The indexes cannot be moved while a folder is being scanned.

## Searching by text

Choose **By text** on the Search screen, type a description and press **Search**.

- Describe what is in the picture: *a child flying a kite*, *a red car in the rain*, *বিয়ের অনুষ্ঠান*.
- Words printed in a picture can be searched too, once the folder has been described: *50% off*, *পার্কিং*.
- A place, a year or a camera in the search is understood when the folder's pictures carry it: *Cox's Bazar 2023*, *last year*. Smriti turns such words into a filter and shows it under the search box. Click the filter to search for the words instead.
- A Bengali search is also searched in English, and the line **Also searched in English as** shows the wording used.

Smriti shows the best 20 pictures, the best first. **Show at most**, on the right above the results, changes that to 50, 100, 200 or 500; the choice is remembered. Fewer pictures appear when fewer have to do with the words: weak matches are left out, whatever the number chosen. When nothing has to do with the words, it says **Nothing was found**.

The first search after starting the app takes longer, because the models are being loaded.

### Choosing the folders

The folder list beside the search box chooses where to search: every folder, or only some of them.

### Filters

The bar under the search box narrows a search by **Year**, **Place**, **Camera** and **Kind of picture** (photos, screenshots, documents, graphics). A kind can be shown alone or hidden. With filters and no words, Smriti lists every picture that passes, newest first.

### Events

An event is four or more pictures taken within a few hours of each other. When an event matches a search, it is shown above the results. **Show the pictures of this event** lists them from first to last.

## Searching by image

Choose **By image**, then **Choose a picture…**, or drop a picture file on the window. The picture can come from anywhere on the PC; it does not have to be in a folder Smriti knows.

Smriti marks the objects it sees in the picture.

- **Whole picture** searches with all of it.
- Click a box or a name to search for that object alone.
- Drag a rectangle on the picture to search for that part of it.

The slider sets what "similar" means. Toward **Same object or place** finds the very same thing again: the same building, the same toy. Toward **Same kind of scene** finds pictures of the same sort: other beaches, other weddings.

**Find similar** on any result starts a search by image with that picture.

## Reading the results

Hold the mouse over a picture to see its file name, its size and why it was found.

- **Click** a picture to open its details.
- **Double-click** a picture to show the file in File Explorer.

The details show:

- **Description**: what Smriti wrote about the picture.
- **Text in the picture**: the printed words it read.
- **Why it was found**: which of Smriti's ways of looking matched, and how high the picture stood in each. *What the picture shows* is the picture itself against the words. *Its description* and *words in its description or text* come from what was written and read.
- A box on the picture, when one part of it matches the words better than the picture as a whole.
- **More from this event**, **Find similar**, **Show the file** and **Close**.

Notes above the results say when a folder is not fully scanned yet, for example that only some pictures are searchable or described so far.

## Gallery

The Gallery shows every picture of one folder. Choose the folder at the top right. Double-click a picture to show the file in File Explorer.

**Events** lists the folder's events, each with its date, place and number of pictures. Click one to see its pictures in Search.

### Similar shots

**Similar shots** lists pictures that were taken within two minutes of each other and look alike: a burst, or the same scene photographed a few times to get one good picture. Each set is one row, in the order the pictures were taken, with the newest set first.

- It helps to find the sets where only one or two pictures are worth keeping. Smriti itself never deletes or changes a picture: double-click one to show its file, and decide there.
- A set needs pictures that carry the date and time they were taken. Screenshots and downloaded pictures usually do not, so they are not grouped.
- The sets are made at the end of a scan, once the step that finds objects has reached the pictures.
- Pictures that look alike but were taken at different times are not put in a set. **Find similar** on a search result finds those.
- Exact and near-exact copies of one picture are not listed as a set either: Smriti already counts those as one picture and shows the number of copies on it.

## Settings

### Engines

Shows which engine does each job. Everything runs on this PC unless an API is chosen here. See *Using an API* below.

### Embedding spaces

For advanced use. An API can make a second set of numbers for the pictures of a folder, kept beside the set made on this PC. Nothing needs to be done here for search to work.

### Models

- **Describe pictures and read the text in them**: switch off to skip the slowest step of a scan. What is already written is kept.
- **Standard** or **Light**: the set of models. The one suggested for this PC is marked.
- **Models folder**: where the model files are kept and downloaded to. **Change…** chooses another folder, for example one on a larger drive or one that already holds the models. Files are not moved; whatever the chosen folder lacks is offered for download. **Use the default folder** goes back to the folder Smriti makes for itself, which the page names.
- **Verify files** checks the downloaded files and deletes any that are damaged, so they can be downloaded again.
- **Delete files** removes the downloaded models. Indexes are kept; search stops until the files are downloaded again.
- **Objects kept per picture**: more finds smaller things and makes the index larger.

### API keys and Spending

Only for using an API. See below.

### Processor

- **Graphics use**: **Auto** runs the models on the graphics card when that works and on the processor otherwise. **Off** runs everything on the processor: slower, and it works on every PC.
- **Processor threads per model**: fewer leaves the PC freer for other work during a scan.

The page also shows the graphics card, the number of processor threads and the memory Smriti found.

### Privacy

**Keep where a picture was taken**: the coordinates from the picture file are kept in the index on this PC. Off: only the name of the place is kept.

### About

The version, the **Terms of use**, the **Components and licences**, and **Open the log folder**.

## Using an API (optional)

Smriti needs no account and no API. An API from Anthropic (Claude), Google (Gemini) or OpenAI can do some jobs in place of the models on this PC, for example describing pictures. It needs the internet and a key from that company, and that company charges the key's owner for it.

1. Open **Settings**, then **API keys**. Paste the key and press **Save**. The key is kept in Windows Credential Manager and is never shown again. **Test** sends one small drawing that ships with Smriti, not a picture from the PC.
2. Open **Settings**, then **Engines**, and choose the API for a job.
3. On the **Folders** screen, a folder then shows how many pictures would be sent and the estimated cost. Nothing is sent until **Send and describe** is pressed for that folder. **Do not send this folder** keeps it on this PC.

What is sent, when an API is chosen:

| Job | What goes to the API |
|---|---|
| Describing pictures | A small copy of each picture, once |
| Reading the query | The words typed in the search box, and only with **Allow query text to be sent to an API** switched on |
| Checking the top results | Small copies of the first results, with every search |

**Spending** sets a limit in US dollars. Smriti asks first when the estimate for a run is over it, and lists what was used in the last 30 days. The figures are estimates from list prices; the company's own bill is what counts.

## Privacy

- Pictures are never changed, moved or uploaded by Smriti.
- With the default settings nothing leaves the PC. The internet is used only to download the models.
- The index of a folder is kept in Smriti's own data folder on this PC, not inside the folder of pictures.
- API keys are kept in Windows Credential Manager.
- The log holds no pictures and no API keys.

## Problems and answers

**The search box is replaced by "Search needs its models".** The models are not downloaded yet, or the download was stopped. Press **Continue the download**.

**The models are on the PC, and Smriti still asks to download them.** They are in another folder than the one Smriti looks in. Open **Settings**, **Models**, and under **Models folder** press **Change…** and choose the folder that holds them.

**The drive Windows is on is filling up.** The indexes are the part that grows. On the Folders screen, under **Where the indexes are kept**, press **Change…** and choose a folder on a larger drive.

**Starting Smriti again does not open a second window.** Only one copy of Smriti runs at a time, so that two copies never write the same index. A second start brings the window that is already open to the front.

**"Not enough free memory to load" a model.** Other programs have used up the PC's memory. Close some of them, a browser with many tabs above all. Smriti tries the model again by itself within half a minute; it does not need to be restarted.

**The first search is slow.** The models are loaded at the first search after the app starts. Later searches are faster.

**A picture that is in the folder is not found.** Look at the notes above the results and at the folder's card: the scan may not have reached it yet. Press **Scan now**. A picture added while Smriti was closed is found by the next scan.

**Words printed in a picture are not found.** They are read in the describing step, which runs last. The folder's card shows how many pictures are described. Small, painted or handwritten Bengali lettering is often read wrongly.

**HEIC pictures are listed as unreadable.** Install *HEIF Image Extensions* and *HEVC Video Extensions* from the Microsoft Store, then press **Scan now**.

**"This folder is not there right now."** Reconnect the drive, or use **Relocate…**.

**Scanning makes the PC slow.** Press **Pause** on the folder, or lower **Processor threads per model** under Settings, Processor.

**A model "cannot be used" on the graphics card.** Smriti checks each model on the graphics card and uses the processor for one that fails. Search still works, more slowly. Set **Graphics use** to **Off** if the graphics card causes trouble.

**A search answers with unrelated pictures.** Smriti shows the nearest pictures it has, even when none is a good match. Try plainer words that name what is visible, or add a filter.

**Something went wrong and it has to be reported.** Open **Settings**, **About**, **Open the log folder**, and send the file *smriti.log* with a description of what happened.

## Removing Smriti

Uninstall it from Windows Settings, Apps. The uninstaller offers **Delete the application data**. Ticked, it removes the models, every index and the saved API keys. Unticked, they are kept for a later installation. The pictures are never touched.

Indexes that were moved to a chosen folder are not in the application data, so the uninstaller leaves them. Move them back with **Use the default folder** before uninstalling, or delete the `Smriti indexes` folder by hand afterwards.

## Keys

| Key | What it does |
|---|---|
| F1 | Opens this help at the part about the current screen |
| Enter, in the search box | Searches |
