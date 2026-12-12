# PlantDoc disease classification

[Report](main.pdf) · [Notebook](project.ipynb) · [Test scores and confusion counts](results/final_test_results.csv)

The project compares logistic regression using RGB histograms and adjacent pixel pairs with a two-block CNN trained with and without augmentation. Diseased plants are the positive class. The models use the same test split of 258 images. An earlier 10-bin logistic regression experiment also evaluated this split.

## Reproduce the final table

From this directory, install the packages in requirements.txt in a Python environment with Jupyter support. The recorded experiments used Python 3.13 and CPU PyTorch. Run the following commands in a fresh checkout.

    python -m pip install -r requirements.txt
    python prepare.py

Open project.ipynb in that environment. Run the imports cell, the cell defining PlantCNN, and the Final Results cell in that order. This refits logistic regression on the saved training features, loads both CNN checkpoints and writes build/final_test_results.csv. The reference scores are in results/.

## Run the full notebook

Download the [original classification dataset ZIP](https://github.com/pratikkayal/PlantDoc-Dataset/archive/5467f6012d78d1c446145d5f582da6096f852ae8.zip). Keep it zipped so filenames incompatible with Windows can be handled directly. Pass its path to the script.

    python prepare.py --images path/to/PlantDoc.zip

The script matches image bytes against the SHA-256 hashes in data/dataset_split.csv and restores the merged folder layout. Run the notebook from the top. Training all CNN candidates and folds can take considerable time on CPU. The notebook writes intermediate files to build/. The LaTeX source uses the exported plots in figures/. Compile main.tex twice with pdfLaTeX to resolve references.

## Dataset attribution

Davinder Singh, Naman Jain, Pranjali Jain, Pratik Kayal, Sudhakar Kumawat and Nipun Batra. [PlantDoc: A Dataset for Visual Plant Disease Detection](https://doi.org/10.1145/3371158.3371196), 2020. [Source repository](https://github.com/pratikkayal/PlantDoc-Dataset) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Dataset license](data/PlantDoc-LICENSE.txt).

The prepared data merge the original splits, use portable filenames, assign binary health labels and group exact duplicates in the same split. The feature archive contains normalized histograms and transition counts. The CNN archive excludes one grayscale image and contains resized 64 × 64 RGB images normalized to [0, 1].

## AI Usage Statement

I used ChatGPT to discuss the models and suggest candidate hyperparameter values. I used OpenAI Codex through the desktop chat to work on the local project files and run Python and LaTeX commands in the terminal.

Codex helped me recover the PlantDoc repositories on Windows, set up the Python environment, and write, debug, and run the Jupyter notebook and supporting scripts. This included merging the dataset, checking for duplicates, creating the splits, extracting and validating image features, and preparing the images for the CNN. Codex implemented and ran the logistic regression and CNN experiments, including hyperparameter searches, data augmentation, five-fold cross-validation, and test evaluation. The numerical results came from running this code on the PlantDoc images.

I supplied draft wording and my interpretation of the results through the chat. I used Codex to discuss the methods, check calculations, revise the English, typeset equations, find references, generate plots and tables, and compile and check the report. Codex also helped me prepare the GitHub files and verify that the published code reproduced the test results.
