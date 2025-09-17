# Medical Report RAG Application

## Overview
This application is designed to facilitate the ingestion, retrieval, and summarization of medical reports using a Retrieval-Augmented Generation (RAG) approach. It leverages a Chroma database for efficient data storage and retrieval.

## Project Structure
```
app.py
requiremtn.txt
chroma_db/
    chroma.sqlite3
    cbbddef4-973c-4bc9-b409-d0900860a584/
        data_level0.bin
        header.bin
        length.bin
        link_lists.bin
src/
    ingestion.py
    retrieval.py
    summarization.py
```

### Key Components
- **`app.py`**: The main entry point for the application.
- **`requiremtn.txt`**: Contains the list of dependencies required to run the application.
- **`chroma_db/`**: Directory containing the Chroma database files.
- **`src/`**: Contains the core modules:
  - `ingestion.py`: Handles the ingestion of medical reports into the database.
  - `retrieval.py`: Manages the retrieval of relevant data from the database.
  - `summarization.py`: Summarizes the retrieved data.

## Setup Instructions

### Prerequisites
- Python 3.10 or higher
- pip (Python package installer)

### Installation
1. Clone the repository:
   ```bash
   git clone <repository-url>
   ```
2. Navigate to the project directory:
   ```bash
   cd Medial Report RAG Application
   ```
3. Install the required dependencies:
   ```bash
   pip install -r requiremtn.txt
   ```

## Usage
1. Run the application:
   ```bash
   python app.py
   ```
2. Follow the prompts to ingest, retrieve, or summarize medical reports.

## License
This project is licensed under the MIT License. See the LICENSE file for details.

## Contributing
Contributions are welcome! Please open an issue or submit a pull request for any changes or enhancements.

## Contact
For any inquiries, please contact [your-email@example.com].
