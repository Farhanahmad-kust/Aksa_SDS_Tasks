from Scanner import DirectoryScanner
from writer import ResultWriter
from pathlib import Path
folder_path = input("Enter the folder path to scan: ")

scanner = DirectoryScanner(folder_path)
scanner.scan()


files, folders = scanner.getresults()

writer = ResultWriter(Path(__file__).with_name("directory_scan_results.txt"))
writer.write_results(files, folders)

print("Directory scan completed. Results saved to 'directory_scan_results.txt'.")
