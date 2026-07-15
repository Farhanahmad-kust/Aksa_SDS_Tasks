class ResultWriter:
    def __init__(self, output_file):
        self.output_file = output_file

    def write_results(self, files, folders):
        with open(self.output_file, "w") as output_file:
            output_file.write("DIRECTORY SCAN RESULTS\n")
            output_file.write("=" * 30 + "\n\n")

            output_file.write("Folders:\n")
            output_file.write("-" * 30 + "\n")


            for folder in folders:
                output_file.write(folder.format_info())
                output_file.write("------------------------------\n")
            
            output_file.write("\nFiles:\n")
            output_file.write("-" * 30 + "\n")

            for file_info in files:
                output_file.write(file_info.format_info())
                output_file.write("------------------------------\n")
