#!/usr/bin/python
import csv
import sys


def format_csv_for_matlabplot(input_csv, true_output, predicted_output):
    try:
        with open(input_csv, 'r') as infile, \
             open(true_output, 'w') as true_file, \
             open(predicted_output, 'w') as predicted_file:

            reader = csv.DictReader(infile)
            for row in reader:
                true_cap = row['true_capacitance']
                true_file.write(f"{true_cap}\n")
            infile.seek(0)
            next(reader)

            for row in reader:
                predicted_cap = row['predicted_capacitance']
                predicted_file.write(f"{predicted_cap}\n")

        print(f"Successfully created {true_output} and {predicted_output}")

    except Exception as e:
        print(f"Error processing file: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(f"Usage: {sys.argv[0]} <input_csv> <true_output> <predicted_output>")
        sys.exit(1)

    input_csv = sys.argv[1]
    true_output = sys.argv[2]
    predicted_output = sys.argv[3]

    format_csv_for_matlabplot(input_csv, true_output, predicted_output)
