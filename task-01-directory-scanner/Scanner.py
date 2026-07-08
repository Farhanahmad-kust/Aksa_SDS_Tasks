from pathlib import Path
from datetime import datetime
from models import FileInfo, FolderInfo

class DirectoryScanner:
    def __init__(self, folder_path):
        self.folder = Path(folder_path)
        self.files = []
        self.folders = []
    def getresults(self):
        return self.files, self.folders

    def scan(self):
        if not self.folder.exists():
            print(f"The folder '{self.folder}' does not exist.")
            return
        
        if not self.folder.is_dir():
            print(f"The path '{self.folder}' is not a directory.")
            return
        
        for item in self.folder.iterdir():
            if item.is_file():
                info = item.stat()
                last_modified = datetime.fromtimestamp(info.st_mtime).strftime('%Y-%m-%d %H:%M:%S')

                file_info = FileInfo(
                    item.name, 
                    item.suffix,
                    info.st_size, 
                    last_modified
                    )
                self.files.append(file_info)

            elif item.is_dir():
                folder_info = FolderInfo(item.name, str(item))
                self.folders.append(folder_info)

    