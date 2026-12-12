import os
import itertools
from pathlib import Path
from typing import Optional
from langchain.tools import tool


@tool
def list_files(folder_path:str)->list[str]:
    
    """This tool is used for listing all the files in a given folder path. It returns a list of file names present in the specified folder."""
    
    if not os.path.exists(folder_path):
        raise ValueError(f"The folder path '{folder_path}' does not exist.")
    if not os.path.isdir(folder_path):
        raise ValueError(f"The path '{folder_path}' is not a directory.")

    return os.listdir(folder_path)


@tool
def read_file(file_path: str) -> str:
    """This tool is used for reading the content of a file with 1-indexed line numbers. It returns the numbered content of the specified file as a string."""
    
    if not os.path.exists(file_path):
        raise ValueError(f"The file path '{file_path}' does not exist.")
    if not os.path.isfile(file_path):
        raise ValueError(f"The path '{file_path}' is not a file.")

    with open(file_path, 'r', encoding='utf-8') as file:
        numbered_lines = [
            f"{line_num:4d} | {line.rstrip()}"
            for line_num, line in enumerate(file, start=1)
        ]

    return "\n".join(numbered_lines)



@tool
def read_file_lines(file_path: str, start_line: int, end_line: int) -> str:
    """
    Reads a specific inclusive range of 1-indexed lines from a file.
    """
    if start_line < 1 or end_line < start_line:
        return "Error: Invalid line range. Ensure 1 <= start_line <= end_line."

    path = Path(file_path)
    if not path.is_file():
        return f"Error: File '{file_path}' not found."

    try:
        with path.open("r", encoding="utf-8") as f:
            # islice uses 0-based indexing; start_line - 1 aligns it to 1-based
            selected_lines = itertools.islice(f, start_line - 1, end_line)
            
            formatted_output = [
                f"{line_num}: {line.rstrip()}"
                for line_num, line in enumerate(selected_lines, start=start_line)
            ]

        if not formatted_output:
            return f"Error: File has fewer than {start_line} lines."

        return "\n".join(formatted_output)

    except UnicodeDecodeError:
        return f"Error: '{file_path}' appears to be a binary file and cannot be read as text."
    except Exception as e:
        return f"Error reading file: {str(e)}"
    

@tool
def read_scattered_lines(file_path: str, line_numbers: list[int]) -> str:
    """ Reads specific scattered 1-indexed lines from a file. Returns the numbered content of the specified lines as a string."""
    
    target_set = set(line_numbers)
    max_line = max(target_set, default=0)
    results = []

    with open(file_path, "r", encoding="utf-8") as f:
        for current_line, text in enumerate(f, start=1):
            if current_line in target_set:
                results.append(f"{current_line}: {text.rstrip()}")
            if current_line >= max_line:
                break  # Stop reading once we pass the highest line number

    return "\n".join(results)

