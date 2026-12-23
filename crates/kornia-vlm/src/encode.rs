use tokenizers::{EncodeOptions, Token, Tokenizer};

/// Encodes `text` into token ids, with the special tokens of the tokenizer's
/// post-processor (such as `<bos>`) when `add_special_tokens` is set.
///
/// Special tokens spelled out in `text` always map to their own id.
pub(crate) fn encode_ids(
    tokenizer: &Tokenizer,
    text: &str,
    add_special_tokens: bool,
) -> Result<Vec<u32>, tokenizers::Error> {
    let options = EncodeOptions::default().with_add_special_tokens(add_special_tokens);
    let mut tokens = Vec::new();
    tokenizer.encode_into(text, &options, &mut tokens)?;
    Ok(tokens.into_iter().map(Token::id).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::DecodeOptions;

    /// A small byte-level tokenizer with a `<bos>` template and an `<image>` special token.
    const TOKENIZER: &str = r#"{"version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false,
             "normalized": false, "special": true},
            {"id": 10, "content": "<image>", "single_word": false, "lstrip": false, "rstrip": false,
             "normalized": false, "special": true}],
        "normalizer": null,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Digits", "individual_digits": true},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}]},
        "post_processor": {"type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<bos>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 0}}],
            "special_tokens": {"<bos>": {"id": "<bos>", "ids": [0], "tokens": ["<bos>"]}}},
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": {"<bos>": 0, "a": 1, "b": 2, "Ġ": 3, "1": 4, "2": 5, "Ã": 6, "©": 7, "ab": 8, "Ġab": 9},
            "merges": ["a b", "Ġ ab"]}}"#;

    #[test]
    fn special_tokens_are_added_and_kept_only_on_request() -> Result<(), tokenizers::Error> {
        let tokenizer = tokenizers::from_bytes(TOKENIZER)?;
        let text = "<image>ab ab12é";
        let ids: [u32; 7] = [10, 8, 9, 4, 5, 6, 7];

        assert_eq!(encode_ids(&tokenizer, text, false)?, ids);
        let with_bos = encode_ids(&tokenizer, text, true)?;
        assert_eq!(with_bos, [&[0u32][..], &ids].concat());

        assert_eq!(
            tokenizer.decode(&with_bos, &DecodeOptions::keep_specials())?,
            "<bos><image>ab ab12é"
        );
        assert_eq!(
            tokenizer.decode(&with_bos, &DecodeOptions::default())?,
            "ab ab12é"
        );
        // Half of a two-byte character decodes to the replacement character.
        assert_eq!(
            tokenizer.decode(&[6], &DecodeOptions::keep_specials())?,
            "\u{fffd}"
        );
        Ok(())
    }
}
