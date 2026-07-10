from database import init_db, store_pdf_and_pages, export_markdown, export_reconstructed_pdf

# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    init_db()
    document_id = store_pdf_and_pages("./polaris.pdf")
    export_markdown(document_id)
    export_reconstructed_pdf(document_id, output_path="./polaris-reconstructed.pdf")

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
