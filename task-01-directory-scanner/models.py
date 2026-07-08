class FileInfo:
    def __init__(self, name, extension, size, last_modified):
        self.name = name
        self.extension = extension
        self.size = size
        self.last_modified = last_modified

    def format_info(self):
        return f"File: {self.name}\nExtension: {self.extension}\nSize: {self.size} bytes\nLast Modified: {self.last_modified}\n"



class FolderInfo:
    def __init__(self, name, path):
        self.name = name
        self.path = path

    def format_info(self):
        return f"Folder: {self.name}\nPath: {self.path}\n{'-' * 30}\n"
    




    