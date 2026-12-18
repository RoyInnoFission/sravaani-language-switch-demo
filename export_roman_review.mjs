// Requires @oai/artifact-tool. Run after batch_roman_bangla.py completes.
import fs from 'node:fs/promises';
import path from 'node:path';
import { FileBlob, Workbook, SpreadsheetFile } from '@oai/artifact-tool';

const directory = path.resolve(process.argv[2]);
const destination = path.join(directory, 'Sonoscan Roman Bangla review.xlsx');
const reviewNotes = new Map();
try {
  await fs.access(destination);
  const previous = await SpreadsheetFile.importXlsx(await FileBlob.load(destination));
  const table = previous.worksheets.getItem('Caller review').tables.items.find(item => item.name === 'CallerClips');
  if (!table) throw Error('Existing workbook is missing the caller review table');
  for (const row of previous.worksheets.getItem('Caller review').getRange(`B8:L${table.rowCount + 7}`).values) {
    const key = `${row[0]}-part-${String(row[1]).padStart(2, '0')}`;
    if (reviewNotes.has(key)) throw Error('Duplicate call and part in existing workbook');
    reviewNotes.set(key, row.slice(8, 11));
  }
} catch (error) {
  if (error.code !== 'ENOENT') throw error;
}
const manifest = JSON.parse(await fs.readFile(path.join(directory, 'manifest.json'), 'utf8'));
const rows = (await fs.readFile(path.join(directory, 'results.jsonl'), 'utf8'))
  .trim().split('\n').filter(Boolean).map(line => JSON.parse(line));
const byId = new Map(rows.map(row => [row.id, row]));
if (byId.size !== rows.length) throw Error('Duplicate result IDs');
if (manifest.clips.some(clip => !byId.has(clip.id))) throw Error('Batch is incomplete');
const ordered = manifest.clips.map(clip => byId.get(clip.id));
const workbook = Workbook.create();
const sheet = workbook.worksheets.add('Caller review');
sheet.showGridLines = false;
const last = ordered.length + 7;
sheet.getRange(`B2:L${last}`).format.font = { name: 'Helvetica Neue', size: 10 };
sheet.getRange('B2').values = [['Sonoscan caller pronunciation review']];
sheet.getRange('B2').format.font.size = 14;
sheet.getRange('B2:L2').format.borders = { bottom: { style: 'thin', color: '#CBD5DF' } };
sheet.getRange('B3').values = [['Caller review']];
sheet.getRange('B5').values = [[`${ordered.length} clips from ${new Set(ordered.map(row => row.call)).size} calls. Caller parts 2 and 3. Language detection disabled.`]];
sheet.getRange('B6').values = [['Roman Bangla follows the recognized Bangla text. Listen to the audio and enter corrections in the yellow columns.']];
const headers = ['Call ID', 'Part', 'Bangla transcript', 'Roman Bangla pronunciation', 'Audio file', 'Duration (s)', 'Processing (s)', 'Result', 'Corrected Bangla', 'Corrected pronunciation', 'Reviewer notes'];
sheet.getRange('B7:L7').values = [headers];
const values = ordered.map(row => [row.call, row.part, row.bangla, row.roman_bangla,
  row.audio || '', row.duration_s ?? null, row.processing_s, row.status,
  ...(reviewNotes.get(row.id) || ['', '', row.error || (row.chunks > 1 ? 'Long clip decoded in quiet-boundary chunks.' : '')])]);
sheet.getRange(`B8:L${last}`).values = values;
sheet.getRange(`B7:L${last}`).format.rowHeight = 14;
sheet.getRange('B7:L7').format.fill = '#F2F2F2';
sheet.getRange('B7:L7').format.font.bold = true;
sheet.getRange('B7:L7').format.horizontalAlignment = 'center';
sheet.getRange('B7:L7').format.wrapText = true;
sheet.getRange('B7:L7').format.rowHeight = 30;
for (const [column, width] of Object.entries({ B:15, C:6, D:55, E:60, F:36, G:13, H:13, I:11, J:55, K:60, L:38 })) {
  sheet.getRange(`${column}7:${column}${last}`).format.columnWidth = width;
}
sheet.getRange(`D8:F${last}`).format.wrapText = true;
sheet.getRange(`J8:L${last}`).format.wrapText = true;
sheet.getRange(`J8:L${last}`).format.fill = '#FFF4CC';
sheet.getRange(`G8:H${last}`).setNumberFormat('0.000');
sheet.getRange(`B7:L${last}`).format.verticalAlignment = 'center';
// Keep long recognized sentences visible at their final column widths.
for (let i = 0; i < values.length; i++) {
  const lines = Math.max(1, ...[2, 3, 8, 9, 10].map(column => Math.ceil(String(values[i][column] || '').length / 46)));
  sheet.getRange(`B${i + 8}:L${i + 8}`).format.rowHeight = 16 * lines;
}
sheet.getRange('A1:A3').format.columnWidth = 2.83203125;
sheet.freezePanes.freezeRows(7);
const table = sheet.tables.add(`B7:L${last}`, true, 'CallerClips');
table.style = 'TableStyleLight1';
sheet.getRange('B7:L7').format.font.color = '#17212B';
workbook.recalculate();
console.log((await workbook.inspect({kind:'table', range:'Caller review!B7:I10', include:'values', tableMaxRows:4, tableMaxCols:8, maxChars:1500})).ndjson);
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(destination);
const preview = await workbook.render({sheetName:sheet.name, range:'B7:E12', scale:1.5, format:'png'});
await fs.writeFile(path.join(directory, 'review-preview.png'), new Uint8Array(await preview.arrayBuffer()));
console.log(`Exported ${ordered.length} rows`);
