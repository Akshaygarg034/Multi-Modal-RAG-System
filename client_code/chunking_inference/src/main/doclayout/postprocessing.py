class Postprocess:
    @staticmethod
    def process_invoice(prediction_dict):
        predictions = sorted(prediction_dict, key=lambda x: (x['bbox'][1], x['bbox'][0]))
        merged = []
        i = 0
        while i < len(predictions):
            curr = predictions[i]
            words = curr['text'].strip().split()
            word_count = len(words)

            if word_count > 5:
                merged.append(curr)
                i += 1
                continue

            merged_text = curr['text']
            merged_bbox = curr['bbox'][:4]
            max_conf = curr['bbox'][4]
            page_num = curr['bbox'][5]

            while word_count <= 5 and i + 1 < len(predictions):
                i += 1
                next_chunk = predictions[i]
                next_words = next_chunk['text'].strip().split()
                word_count += len(next_words)

                # Merge text
                merged_text = (merged_text + " " + next_chunk['text']).strip()

                # Merge bounding boxes (min x1/y1, max x2/y2)
                merged_bbox = [
                    min(merged_bbox[0], next_chunk['bbox'][0]),
                    min(merged_bbox[1], next_chunk['bbox'][1]),
                    max(merged_bbox[2], next_chunk['bbox'][2]),
                    max(merged_bbox[3], next_chunk['bbox'][3])
                ]
                max_conf = max(max_conf, next_chunk['bbox'][4])
                page_num = next_chunk['bbox'][5]  # assumes same page, adjust logic if multi-page

            merged.append({
                'label': curr['label'],
                'text': merged_text,
                'bbox': merged_bbox + [max_conf, page_num]
            })
            i += 1
        return merged
