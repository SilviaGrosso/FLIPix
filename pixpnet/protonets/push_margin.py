def improves_retrieval_margin(distances, labels, image_ids, prototype_class, incumbent_id, candidate_id):
    """Compare two patches using shared positive anchors and their nearest negatives.

    The distance columns contain the incumbent and candidate's minimum squared
    L2 distance for each training image. Both source images are excluded.
    """
    eligible = (image_ids != incumbent_id) & (image_ids != candidate_id)
    same_class = labels == prototype_class
    positives = distances[eligible & same_class]
    negatives = distances[eligible & ~same_class]
    if positives.size(0) == 0 or negatives.size(0) == 0:
        return False

    anchors = positives[:, 0].argsort(stable=True)[:5]
    anchor_means = positives[anchors].mean(dim=0)
    nearest_negatives = negatives.topk(min(5, negatives.size(0)), dim=0, largest=False).values
    margins = nearest_negatives.mean(dim=0) - anchor_means
    return (margins[1] > margins[0]).item()
