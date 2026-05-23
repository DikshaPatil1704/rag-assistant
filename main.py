from app.graph import app_graph


question = input("Ask Question: ")


result = app_graph.invoke({

    "question": question
})


print("\n")
print("Answer:")
print(result["generation"])