# Hussain: summary of prompts given to Claude

Project: Remote photoplethysmography (heart rate from face video).
The prompts are summarised and reworded, in the order they were given.

## 1. Reference heart-rate timestamps
1. How can I get WhatsApp message times with seconds instead of only minutes? Can it be done through Android's `msgstore.db`?
2. Use the exported chat with seconds to put the actual times into the scenario ground-truth files and remove the made-up times.

## 2. Ablation and region-of-interest study
3. Run the ablation on scenario 1 of each video at "300 frames per second".
4. Cancel that run and do it only for S1 (rest) for all three people.
5. Also run it for different regions of interest (forehead, left and right cheeks, nose) and report the average.
6. Use only the first 5 seconds of each video.
7. Is there a common 5-second window across the S1 videos with the most readings? What time range do the S1 readings share?
8. Continue the run without stopping it, and report the results.

## 3. Report
9. Create a short (4-5 page) `report.tex` with abstract, introduction, background, methodology for each method, the dataset and its link, comparative results, final findings and references. Draw diagrams with TikZ, compile it and give me the PDF.
10. Add the results to the report.
11. Add the full-video results to section 5.1, using the scenario results computed earlier.

## 4. Dataset download script
12. Write a script that downloads the videos from the Google Drive folder and runs all scenarios on them. Add the Drive link to the README and the report.

## 5. Progress and housekeeping
13. Several status checks: how long will it take, how much time is left, does it need internet, how many videos are being processed, and where are the final scenario files saved?
14. Create this summary of my prompts.
