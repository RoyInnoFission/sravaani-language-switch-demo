"""Write an offline reference comparison for saved raw ASR and Roman Bangla outputs."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

from playback.doctor_names import doctor_text
from playback.roman_bangla import roman_bangla


def review_row(row):
    field = next((key for key in ('raw_bangla', 'raw_text', 'bangla', 'transcript', 'text') if key in row), None)
    if field is None or not isinstance(row[field], str):
        raise ValueError('Record needs a text field containing the ASR transcript')
    raw = row[field]
    reading = roman_bangla(raw) or ''
    matches = doctor_text(raw)['doctor_matches']
    saved = row.get('roman_bangla')
    return dict(clip=row.get('id', ''), source_field=field, raw_bangla=raw,
                saved_roman_bangla=saved or '', roman_from_raw=reading,
                saved_roman_matches_raw_rendering=(saved == reading) if saved is not None else '',
                reference_names='; '.join(dict.fromkeys(m['doctor'] for m in matches)),
                matched_text='; '.join(m['text'] for m in matches),
                review_note='Unverified reference alias match' if matches else
                            'No exact alias match; inspect the raw text and doctor list')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.results.resolve() == args.output.resolve() or (args.output.exists() and args.results.samefile(args.output)):
        parser.error('Choose an output file separate from the input results')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8-sig', newline='',
                                     dir=args.output.parent, delete=False) as target:
        temporary = Path(target.name)
        try:
            with args.results.open(encoding='utf8') as source:
                writer = None
                count = 0
                for line in source:
                    if not line.strip():
                        continue
                    comparison = review_row(json.loads(line))
                    if writer is None:
                        writer = csv.DictWriter(target, fieldnames=list(comparison))
                        writer.writeheader()
                    writer.writerow(comparison)
                    count += 1
        except BaseException:
            target.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'Reviewed {count} saved records against the reference directory')


if __name__ == '__main__':
    main()
